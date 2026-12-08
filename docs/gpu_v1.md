# Dokumentacja CUDA V1: Podstawowa Implementacja Kernela Mandelbrota

## 1. Wprowadzenie i Cel
Wersja V1 stanowi podstawową implementację równoległego algorytmu wyznaczania zbioru Mandelbrota przy użyciu biblioteki CUDA na karcie graficznej GPU (NVIDIA RTX 3070, Architektura Ampere, Compute Capability 8.6). Głównym celem V1 jest stworzenie poprawnego numerycznie, jednowątkowego na piksel kernela obliczeniowego oraz establecimiento wiarygodnej metodologii pomiaru czasu wykonania.

## 2. Architektura i Konfiguracja Algorytmu
- **Algorytm:** Iteracyjne wyznaczanie czasu ucieczki (Escape Time) dla liczby zespolonej $c = c_x + i c_y$, gdzie $z_{n+1} = z_n^2 + c$, z kryterium zbieżności $|z|^2 \le 4.0$ oraz maksymalną liczbą iteracji `maxIterations = 1000`.
- **Precyzja:** Podwójna precyzja (`double`) w celu zachowania pełnej zgodności wyników z referencyjną implementacją na CPU.
- **Konfiguracja Bloków i Siatki:** 
  - Rozmiar bloku (Block Size): $16 \times 16$ wątków (łącznie 256 wątków na blok).
  - Siatka (Grid Size): Dobierana dynamicznie w zależności od rozdzielczości obrazu:
    $$\text{GridX} = \lceil \text{width} / 16 \rceil, \quad \text{GridY} = \lceil \text{height} / 16 \rceil$$
- **Flaga Kompilacji:** Kompilacja z flagą `--fmad=false` w celu wyłączenia automatycznej fuzji operacji mnożenia i dodawania (FMA), co eliminuje rozbieżności numeryczne między architekturą CPU x86 a GPU NVIDIA.

## 3. Metodologia Pomiaru Czasu
W celu zapewnienia rzetelności pomiarów wydajnościowych, wdrożono rygorystyczny podział na fazy oraz mechanizmy synchronizacji:
1. **Alokacja Pamięci:** Pomiar czasu operacji `cudaMalloc` z użyciem `std::chrono::steady_clock`.
2. **Warmup (Rozgrzewka GPU):** Wykonanie jednego pełnego przejścia kernela przed właściwym pomiarem w celu zainicjalizowania kontekstu CUDA oraz eliminacji narzutu pierwszego uruchomienia (cold start).
3. **Czas Wykonania Kernela:** Użycie **wydarzeń CUDA (`cudaEvent_t`)** (`cudaEventRecord`, `cudaEventSynchronize`, `cudaEventElapsedTime`) dla 3 niezależnych przebiegów. Z pomiarów wybierana jest **mediana** (`std::sort`), co skutecznie eliminuje jitter systemowy.
4. **Transfer Danych (Device-to-Host):** Pomiar czasu kopiowania pamięci z VRAM do RAM za pomocą `cudaMemcpy` z użyciem `std::chrono`.
5. **Czas Całkowity GPU (`total_gpu_time_ms`):** Suma czasu alokacji, mediany czasu kernela oraz transferu D→H.

## 4. Wyniki Wydajnościowe i Analiza (Rozdzielczość 1024x1024)
Dla standardowej rozdzielczości $1024 \times 1024$ pikseli przy `maxIterations = 1000` (na podstawie `results/gpu_v1_benchmark.csv` oraz `profiling/gpu_timing_breakdown.csv`):

| Metryka | Wartość |
|---------|---------|
| Czas alokacji pamięci | 0.1245 ms |
| Czas wykonania kernela (mediana z 3 przebiegów, 16×16) | 18.33 ms |
| Czas transferu D→H | 0.34 ms |
| Całkowity czas GPU (alloc + kernel + copy) | 18.79 ms |

**Porównanie z CPU:**
> **⚠️ UWAGA:** Porównanie wydajności CPU vs GPU wymaga uzgodnienia z wynikami pomiarów CPU kolegi. Poniższe przyspieszenie jest szacunkowe i zostanie zweryfikowane po wymianie danych.

- Oczekiwane przyspieszenie względem sekwencyjnego CPU: ~27-30× (wymaga potwierdzenia)

## 5. Wnioski
Implementacja CUDA V1 spełnia wszystkie założenia funkcjonalne i wydajnościowe. Stanowi solidną bazę pod dalsze optymalizacje realizowane w wersji V2 (tuning rozmiarów bloków, obsługa wielu rozdzielczości, szczegółowy profilaryczny podział czasowy).
