# `vkstream`: Standalone C++23 VRAM Streaming & Tiling over `vkrt`

Eigenständige, modell-agnostische Streaming-, Caching- und Tiling-Schicht über `vkrt`. Linkt ausschließlich gegen `vkrt` (keine Anwendungs-/LLM-/Vulkan-Header-Abhängigkeiten).

## Warum braucht man `vkstream`?

- **Daten sind oft größer als der GPU-Speicher (VRAM):** Zum Beispiel passt ein 65-GB-Modell nicht in eine 8-GB-Grafikkarte. Die GPU muss deshalb ständig neue Teile aus dem RAM oder von der SSD nachladen.
- **Einzelne Kopien bremsen PCIe aus:** Ein normaler `memcpy` auf einem CPU-Kern ist oft langsamer als der PCIe-Bus. Und wenn die GPU während jedes Transfers komplett anhält, verliert man massiv Rechenzeit.
- **Immer wiederkehrende Schemata:** Statt in jedem Programmteil erneut Chunk-Größen auszurechnen, Ping/Pong-Puffer zu bauen oder Cache-Slots manuell freizugeben, bündelt `vkstream` genau diese Mechanik an einer Stelle.

## Wie funktioniert das?

1. **Parallel nachladen (`DmaPipe`):** Große Daten werden in handliche `16 MiB`-Stücke geteilt und über zwei abwechselnde Puffer (Ping/Pong) per Multi-Thread-Kopie und GPU-Transfer-Queue geschickt. Während Stück 1 schon über PCIe zur GPU läuft, bereitet die CPU bereits Stück 2 vor. Teilen sich CPU und GPU den Speicher (z. B. iGPU/UMA), fällt der Umweg über Puffer komplett weg.
2. **Schlauer VRAM-Cache (`HostStagingPool` + `StreamCache`):**
   - `HostStagingPool` legt häufig gebrauchte Datenblöcke (`UnitId`) einmalig fest im gepinnten RAM ab, sodass die GPU sie später direkt per DMA abholen kann, ohne dass die CPU überhaupt kopieren muss.
   - `StreamCache` verwaltet einen kleinen Pool aus VRAM-Slots (als **LRU-Cache** für "häufig Gebrauchtes behalten" oder **Ping/Pong** für sequentielles Durchstreamen). Liegt ein Block schon im VRAM (*Hit*), wird ohne Pause weitergerechnet; fehlt er (*Miss*), wartet nur die GPU per Timeline-Semaphore kurz auf das Nachladen.
   - Über `prefetch(...)` oder `SlotGuard(..., next)` startet das Laden des nächsten Blocks schon, während der aktuelle noch berechnet wird. `ScopedExpansion` leiht sich vorübergehend freien VRAM (z. B. wenn gerade weniger Arbeitspeicher gebraucht wird) für zusätzliche Cache-Slots und räumt sie am Scope-Ende automatisch wieder auf.
3. **Automatisch in Streifen schneiden (`tiled.hpp`):** Passt ein N-D-Tensor (z. B. `[Batch, Seq, Dim]` oder 2D-Matrix) nicht auf einmal ins VRAM, berechnet `compute_strip` anhand des freien Budgets die passende Streifengröße. `stream` schiebt dann automatisch Streifen für Streifen auf die GPU, rechnet und lädt die Ergebnisse zurück (bzw. `upload_tile` / `download_tile` für 2D-Untermatrizen). Sind mehrere GPUs vorhanden, verteilt `stream_multi_gpu` die Arbeit dynamisch per Work-Stealing auf alle Karten.

## Bausteine

- **`DmaPipe`** ([dma_pipe.hpp](dma_pipe.hpp)): Pipelined 2-Slot Ping/Pong-DMA (`16 MiB` Chunks, paralleles `memcpy` + `transfer_async` über Timeline-Semaphores) sowie UMA/ReBAR-Fast-Path ohne Staging-Kopie.
- **`HostStagingPool`** ([stream_cache.hpp](stream_cache.hpp)): Packt Host-Blobs 64-B-aligned in `<= 1 GiB` `HOST_CACHED`-Slabs für Zero-Copy-DMA ohne Per-Step-CPU-Memcpy.
- **`StreamCache` & `SlotGuard` & `ScopedExpansion`** ([stream_cache.hpp](stream_cache.hpp)): Slabbed VRAM-Cache mit O(1)-`UnitId`-Lookup, `Lru`/`PingPong`-Eviction, asynchronem Prefetch, lazy Batch-Submit und temporärer RAII-Pool-Erweiterung.
- **`tiled.hpp`** ([tiled.hpp](tiled.hpp)): N-D `TensorSpan<T, Rank>` (inkl. `MatrixSpan<T>`), `compute_strip`, `stream` / `stream_in`, `Tile2D` (`upload_tile` / `download_tile`) und `stream_multi_gpu`.

---

## Beispiel 1: Pipelined Host→VRAM-DMA (`DmaPipe`)

```cpp
// 1. Grafikkarte öffnen und eine DMA-Pipeline dafür anlegen (hat intern 2 Wechselpuffer).
vkrt::ComputeDevice dev = vkrt::ComputeDevice::create();
vkstream::DmaPipe pipe{dev};

// 2. Großen Datenblock im normalen PC-RAM anlegen + passenden Platz im GPU-VRAM reservieren.
std::vector<std::byte> host_blob(64ULL << 20); // 64 MiB im RAM
vkrt::RawBuffer vram_dst = dev.alloc_raw_device(host_blob.size()); // 64 MiB im VRAM

// 3. Wie viele 16-MiB-Häppchen braucht die Pipeline? (Bei 64 MiB: 4 Schritte; bei iGPU/UMA: 1)
//    .slice() = "Zeiger+Größe auf das gesamte Ziel im VRAM" (wie std::span für GPU-Speicher).
const std::uint64_t steps = pipe.required_steps(host_blob.size(), vram_dst.slice());

// 4. Kopieren im Hintergrund starten: CPU schaufelt schon Häppchen 2, während Häppchen 1 über PCIe fliegt.
//    Wir zählen die Stoppuhr-Schritte von 1 bis `steps`.
if (pipe.stream_async(host_blob, vram_dst.slice(), 1ULL, steps)) {
    // 5. Der GPU sagen: "Rechne erst weiter, wenn Transfer-Schritt `steps` fertig angekommen ist!"
    //    (Die CPU blockiert hier NICHT, sondern darf schon nächste Shader einreihen.)
    dev.wait_transfer_on_gpu(steps);
}
```

---

## Beispiel 2: `StreamCache` + `SlotGuard` + `ScopedExpansion`

```cpp
// 1. Cache anlegen und ihm einmal sagen, wo im RAM/mmap alle Blöcke (UnitId = 0, 1, 2, ...) liegen.
//    Policy::Lru = "Wenn VRAM voll ist, fliegt der Block raus, der am längsten nicht genutzt wurde."
vkstream::StreamCache cache;
cache.init(dev, unit_spans, {.policy = vkstream::EvictionPolicy::Lru});

// 2. 16 feste Parkplätze (Slots) im VRAM bauen – jeder so groß wie der größte Block.
(void)cache.add_slab_slots(16u, max_unit_bytes, vkstream::SlotClass::General);

// 3. Die wichtigsten Blöcke schon vorab einmalig hochladen, damit der Cache nicht kalt startet.
cache.prewarm(hot_unit_ids);

{
    // 4. Optional: Gerade ist noch extra VRAM frei -> leih dir temporär mehr Parkplätze!
    //    Sobald das `}` unten erreicht wird, räumt `extra` die Zusatzplätze automatisch wieder weg.
    vkstream::ScopedExpansion extra{cache, free_extra_vram, max_unit_bytes};

    // 5. Neuen Schritt starten (alte Sperren lösen) und kommende Blöcke schon mal im Hintergrund laden.
    cache.begin_step();
    cache.prefetch(upcoming_unit_ids);

    for (vkstream::UnitId id : active_units) {
        // 6. Block `id` anfordern:
        //    - Liegt er schon im VRAM (Hit)? -> Sofort 64-Bit-GPU-Adresse zurück, 0 Wartezeit!
        //    - Fehlt er (Miss)? -> Kurz nachladen + GPU wartet genau auf diesen Transfer.
        //    `slot` sperrt den Parkplatz, solange der Loop-Durchlauf läuft, und gibt ihn am `}` frei.
        vkstream::SlotGuard slot{cache, id};
        use_device_addr(slot.addr()); // GPU-Adresse direkt an deinen Shader übergeben
    }
} // <- Hier räumt `ScopedExpansion` die geliehenen Zusatz-Slots wieder sauber auf
```

---

## Beispiel 3: N-D Tiling (`TensorSpan`, `stream`, `Tile2D` & `stream_multi_gpu`)

```cpp
// 1. N-D Tensor im RAM beschreiben (Rank wird per CTAD automatisch aus der Achszahl erkannt, hier 3D).
vkstream::TensorSpan<const float, 3> in_3d{host_in.data(), num_seqs, seq_len, dim};
vkstream::TensorSpan<float, 3>       out_3d{host_out.data(), num_seqs, seq_len, dim};

// 2. Ausrechnen, wie viele äußere Scheiben (hier Sequenzen) auf einmal ins VRAM-Budget passen.
const std::uint32_t strip = vkstream::compute_strip(in_3d, vram_budget);

// 3. Genau EINEN Eingabe- und EINEN Ausgabe-Puffer für `strip` Scheiben im VRAM anlegen (wird recycelt).
vkrt::Buffer<float> d_in  = dev.alloc_device<float>(std::size_t{strip} * in_3d.slice_elems());
vkrt::Buffer<float> d_out = dev.alloc_device<float>(std::size_t{strip} * out_3d.slice_elems());

// 4. Den kompletten 3D-Tensor automatisch Scheiben-weise durch die GPU schieben:
//    Pro Chunk macht `stream` automatisch: upload(slices) -> compute(beg, len) -> download(slices).
const bool ok = vkstream::stream(
    in_3d, out_3d, strip, d_in.slice(), d_out.slice(),
    [&](std::uint32_t /*beg*/, std::uint32_t len) noexcept {
        const std::size_t bytes = std::size_t{len} * in_3d.slice_bytes();
        vkrt::Batch batch = dev.batch(); // Kommandos sammeln, am `}` automatisch ausführen
        dev.copy(d_in.slice(0, bytes), d_out.slice(0, bytes));
    });
```

---

## Demo bauen & ausführen

```bash
cmake -B build && cmake --build build --target vkstream_demo -j8
./build/vkstream_demo
```
