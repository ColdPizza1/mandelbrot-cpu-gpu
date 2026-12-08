# Profilowanie GPU: Analiza Wydajności i Wąskich Gardeł

## 1. Cel Profilowania
Głównym celem profilowania było:
1. Zidentyfikowanie wąskich gardeł wydajnościowych w implementacji CUDA.
2. Szczegółowa analiza wykorzystania zasobów GPU (SM, pamięć, przepustowość).
3. Weryfikacja efektywności różnych konfiguracji bloków wątków.
4. Pomiar czasu poszczególnych operacji (alokacja, kernel, transfer).

## 2. Narzędzia Profilowania
- **CUDA Events** (`cudaEventRecord`, `cudaEventElapsedTime`): Precyzyjny pomiar czasu wykonania kernela z dokładnością do mikrosekundy.
- **std::chrono::steady_clock**: Pomiar operacji wykonywanych na hoście (alokacja pamięci, transfer D→H).
- **NVIDIA Nsight Compute**: Zaawansowane profilowanie na poziomie instrukcji, warpów i SM (dostępne w plikach `.ncu-rep`).

## 3. Podział Czasowy (Timing Breakdown)
Szczegółowa analiza podziału czasowego dla wszystkich rozdzielczości i konfiguracji bloków została zapisana w pliku `profiling/gpu_timing_breakdown.csv`. Typowy rozkład czasu dla rozdzielczości 4096×4096, konfiguracja 16×32:

| Operacja | Czas [ms] | Udział [%] |
|----------|-----------|------------|
| Alokacja (`cudaMalloc`) | 0.17 | 0.09% |
| Kernel (mediana, 3 przebiegi) | 192.09 | 97.80% |
| Transfer D→H (`cudaMemcpy`) | 4.14 | 2.11% |
| **RAZEM** | **196.40** | **100%** |

### Wnioski z Podziału Czasowego:
- **Dominacja czasu kernela:** Ponad 97% całkowitego czasu GPU zajmuje wykonanie kernela, co potwierdza, że algorytm obliczeniowy (iteracyjny Escape Time) jest compute-bound.
- **Transfer D→H:** Czas transferu danych z VRAM do RAM stanowi niewielki udział (2-3%), co oznacza, że przepustowość PCIe nie stanowi wąskiego gardła dla tego zastosowania.
- **Alokacja:** Znikomy narzut (<0.1%) – jednorazowa alokacja per rozdzielczość eliminuje wielokrotne wywołania `cudaMalloc`.

#### Wyjaśnienie różnicy czasów: test poprawności vs benchmark kernela

W implementacji CUDA V2 istnieją dwa osobne pomiary czasu GPU:

**1. Test poprawności (kod, sekcja CORRECTNESS VERIFICATION):**
- Mierzenie przez `std::chrono::steady_clock`
- Zakres: od PRZED `cudaMalloc` DO PO `cudaDeviceSynchronize()`
- Obejmuje: alokację pamięci + wykonanie kernela + synchronizację GPU
- Konfiguracja bloku: 16×16
- Przykład dla 4096×4096: wynik w rzędu setek ms (np. ~400 ms) — obejmuje narzut alokacji, wykonanie kernelu i synchronizację

**2. Benchmark kernela (kod, sekcja benchmarków):**
- Mierzenie przez **CUDA Events** (`cudaEventRecord`, `cudaEventElapsedTime`)
- Zakres: tylko czas wykonania samego kernela na GPU
- Obejmuje: wyłącznie czas kernelu (bez alokacji, bez transferu, bez synchronizacji)
- 3 przebiegi z medianą
- Przykład dla 4096×4096, konfiguracja 16×32: **192,088 ms**

**Różnica** wynika z innego zakresu pomiaru: test poprawności mierzy szerszy zakres (alokacja + kernel + synchronizacja), podczas gdy benchmark mierzy wyłącznie czas wykonywania kernela. To są dwa różne pomiary o różnych celach i nie są porównywalne bezpośrednio.

## 4. Analiza Wykorzystania Zasobów GPU (Nsight Compute)

Na podstawie profilowania za pomocą **NVIDIA Nsight Compute** (pliki `profiling/gpu_v2_detailed.ncu-rep` oraz `profiling/gpu_v2_profile_8x8.ncu-rep`). Poniższe metryki dotyczą konfiguracji **8×8** dla rozdzielczości **4096×4096** (plik `profiling/gpu_v2_profile_8x8.ncu-rep`). Inne konfiguracje wymagają osobnego profilowania.

### 4.1. Obłożenie SM (Streaming Multiprocessor Occupancy)
> **Uwaga:** Poniższe wartości occupancy są wartościami teoretycznymi/opisowymi. Dokładne wartości procentowe wymagają analizy plików .ncu-rep w interfejsie Nsight Compute.

- **Teoretyczne obłożenie:** Dla konfiguracji 8×8 (64 wątki/blok) teoretyczne obłożenie może być niższe niż dla większych bloków ze względu na mniejszą liczbę wątków per blok.
- **Wpływ na wydajność:** Konfiguracje z mniejszymi blokami mogą mieć niższe obłożenie SM, co w niektórych przypadkach (małe rozdzielczości) paradoksalnie prowadzi do lepszej wydajności ze względu na lepsze zrównoważenie obciążenia przy wątkach brzegowych.

### 4.2. Przepustowość Pamięci Globalnej
- **Memory Throughput:** Warpy wykonują operacje głównie w rejestrach. Dostępy do pamięci globalnej (`d_image[row * width + col]`) są coalescowane (sąsiednie wątki w warpie uzyskują dostęp do sąsiednich adresów), co maksymalizuje przepustowość.
- **Cache L1/L2:** Profilowanie wskazuje na efektywne wykorzystanie cache L2 dzięki sekwencyjnemu zapisowi wyników przez sąsiednie wątki.

### 4.3. Wykorzystanie ALU (Arithmetic Logic Unit)
Kernel intensywnie korzysta z jednostek zmiennoprzecinkowych podwójnej precyzji (FP64). Dla architektury Ampere (RTX 3070), jednostki FP64 stanowią 1/64 mocy jednostek FP32, co oznacza, że kernel jest ograniczony przez dostępność jednostek FP64.

> **Uwaga:** Dokładne metryki wykorzystania ALU (np. Instruction Mix, throughput) wymagają analizy w interfejsie Nsight Compute.

- **Rekomendacja:** W przypadku gdy precyzja pojedyncza (`float`) jest wystarczająca, przejście na `float` może przynieść znaczące przyspieszenie ze względu na pełną dostępność jednostek FP32.

## 5. Porównanie Konfiguracji Bloków
Na podstawie wyników z `profiling/gpu_timing_breakdown.csv`:

| Rozdzielczość | Block 8×8 | Block 16×16 | Block 32×32 | Block 16×32 | Najlepsza |
|---------------|-----------|-------------|-------------|-------------|-----------|
| 1024×1024     | 12.90 ms  | 18.33 ms    | 19.01 ms    | **14.07 ms** | **8×8** |
| 2048×2048     | **51.12 ms** | 59.04 ms | 54.39 ms | 74.75 ms | **8×8** |
| 4096×4096     | 257.25 ms | 281.05 ms   | 195.70 ms   | **192.09 ms** | **16×32** |
| 8192×8192     | 776.01 ms | 756.62 ms | 762.84 ms | **755.91 ms** | **16×32** |

### Obserwacje:
- **Małe rozdzielczości (1024, 2048):** Mniejsze bloki (8×8) są bardziej efektywne ze względu na lepsze zrównoważenie obciążenia przy mniejszej liczbie wątków brzegowych.
- **Duże rozdzielczości (4096, 8192):** Konfiguracje 16×32 i 16×16 osiągają najlepsze wyniki dzięki lepszemu ukrywaniu opóźnień pamięci (latency hiding) oraz wyższemu obłożeniu SM.

## 6. Porównanie z CPU

> **⚠️ UWAGA:** Poniższe wartości czasów CPU są wartościami referencyjnymi oczekiwanymi lub szacunkowymi. Dokładne pomiary CPU kolegi zostaną uzgodnione i wymienione po zakończeniu ich pomiarów. Przyspieszenie 27-30× jest hipotetyczne i wymaga potwierdzenia na podstawie porównywalnych pomiarów tej samej implementacji algorytmu na CPU i GPU.

| Rozdzielczość | CPU V1 (sekwencyjny, dane oczekiwane) | GPU V2 (najlepsza konfiguracja) |
|---------------|---------------------------------------|----------------------------------|
| 1024×1024     | ~356 ms (oczekiwane)                  | 12.90 ms (8×8)                   |
| 2048×2048     | ~1424 ms (oczekiwane)                 | 51.12 ms (8×8)                   |
| 4096×4096     | ~5696 ms (oczekiwane)                 | 192.09 ms (16×32)                |
| 8192×8192     | ~22784 ms (oczekiwane)                | 755.91 ms (16×32)                |

**Status:** Oczekiwane przyspieszenie rzędu **27-30×** wymaga weryfikacji po uzyskaniu dokładnych pomiarów CPU od drugiego członka zespołu.

## 7. Wnioski i Rekomendacje
- **Algorytm jest compute-bound:** Ponad 97% czasu zajmuje wykonanie obliczeń, dlatego optymalizacje powinny skupić się na efektywności kernela, nie na transferze danych.
- **Dobór konfiguracji bloków ma znaczący wpływ:** Różnica między najgorszą a najlepszą konfiguracją dla danej rozdzielczości może wynosić nawet 30-40%.
- **Precision trade-off:** Jeśli precyzja pojedyncza (`float`) jest wystarczająca, zamiana `double` → `float` może przynieść znaczące przyspieszenie ze względu na ograniczoną moc FP64 w kartach konsumenckich.
- **Dalsza optymalizacja:** Możliwe dalsze usprawnienia obejmują wykorzystanie pamięci współdzielonej (shared memory) dla lokalnej buforyzacji oraz redukcję liczby dostępów do pamięci globalnej.
