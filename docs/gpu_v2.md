# Dokumentacja CUDA V2: Optymalizacja, Tuning Bloków i Weryfikacja Poprawności

## 1. Wprowadzenie i Cel
Wersja V2 stanowi rozwinięcie i kompleksową optymalizację implementacji GPU. Głównymi celami wersji V2 były:
1. **Rozszerzenie testów poprawności CPU–GPU** na wszystkie obsługiwane rozdzielczości ($1024 \times 1024$, $2048 \times 2048$, $4096 \times 4096$, $8192 \times 8192$).
2. **Tuning konfiguracji bloków wątków** (badanie konfiguracji $8\times8$, $16\times16$, $32\times32$ oraz $16\times32$).
3. **Poprawa metodologii pomiaru czasu** poprzez alokację pamięci raz na rozdzielczość, niezależne pomiary kernela z medianą z 3 przebiegów oraz precyzyjne śledzenie narzutu transferu i alokacji.
4. **Automatyczny zapis wynikowych danych benchmarkowych** do struktur CSV (`results/gpu_v2_benchmark.csv` oraz `profiling/gpu_timing_breakdown.csv`).

## 2. Architektura i Konfiguracja Bloków
W ramach optymalizacyjnych przetestowano cztery konfiguracje geometrii bloku:
- **8x8** (64 wątki na blok)
- **16x16** (256 wątków na blok – konfiguracja bazowa)
- **32x32** (1024 wątki na blok – maksymalna liczba wątków w bloku dla arch. Ampere)
- **16x32** (512 wątków na blok – konfiguracja niesymetryczna)

Wszystkie testy wykonano przy zachowaniu flagi `--fmad=false` oraz użyciu podwójnej precyzji (`double`).

## 3. Weryfikacja Poprawności (CPU vs GPU)
Wdrożono rygorystyczny test weryfikacyjny porównujący każdy piksel obrazu wygenerowanego na CPU z wynikiem zwróconym przez kernel CUDA dla wszystkich czterech rozdzielczości:

**Zakres testu:**
- Rozdzielczości: $1024 \times 1024$, $2048 \times 2048$, $4096 \times 4096$, $8192 \times 8192$
- Łączna liczba pikseli: **89,128,960**

**Wyniki weryfikacji:**
- Zgodne piksele: 89,128,960 (100%)
- Niedopasowane piksele: 0
- Maksymalna różnica: 0
- Status: **PASS** we wszystkich przypadkach

**Metodologia testu:**
- Każdy piksel obrazu CPU porównany z odpowiadającym pikselem GPU
- Porównanie bit-exact (wartość całkowita `int` iteracji)
- Test przeprowadzony dla konfiguracji bloku 16×16
- Kompilacja z flagą `--fmad=false` zapewniającą determinizm numeryczny

## 4. Analiza Wyników Benchmarków i Wpływu Geometrii Bloku
Na podstawie wygenerowanych danych (`results/gpu_v2_benchmark.csv` oraz `profiling/gpu_timing_breakdown.csv`):
- **Małe i średnie rozdzielczości (1024x1024, 2048x2048):** Konfiguracje mniejsze oraz niesymetryczne, takie jak **8x8** (ok. 12.90 ms dla 1024x1024) oraz **16x32** (ok. 14.07 ms), osiągają lepsze rezultaty niż standardowe $16\times16$ (18.33 ms). Wynika to z lepszego zrównoważenia obciążenia (load balancing) przy wątkach końcowych brzegowych oraz specyfiki planisty warpów.
- **Wysokie rozdzielczości (4096x4096, 8192x8192):** Konfiguracje większe, w szczególności **32x32** oraz **16x32**, wykazują znakomitą wydajność (np. dla 4096x4096 kernel w konfiguracji 16x32 osiąga medianę **192.09 ms**, podczas gdy 16x16 notuje 281.05 ms), co daje dodatkowe przyspieszenie rzędu ~30% dzięki lepszemu ukrywaniu opóźnień dostępu do pamięci globalnej (latency hiding).

## 5. Podsumowanie
Wersja V2 udowodniła, że odpowiedni dobór konfiguracji bloków wątków oraz rygorystyczna kontrola synchronizacji i alokacji pozwalają w pełni wykorzystać potencjał karty NVIDIA RTX 3070, generując obraz $8192 \times 8192$ w czasie poniżej 0.8 sekundy przy zachowaniu stuprocentowej zgodności z referencją CPU.
