# CPU V1 – Sequential baseline

## Implementacja
- Algorytm Escape Time.
- Obliczenia sekwencyjne.
- Podwójna precyzja (double).
- Przechowywanie wyników w std::vector.
- Zapis obrazu w formacie PGM.
- Pomiar czasu za pomocą std::chrono::steady_clock.

## Eksperyment 1 – optymalizacja kompilatora

Rozdzielczość: 1024 × 1024.
Maksymalna liczba iteracji: 1000.
Liczba powtórzeń: 3.

- Mediana O0: 833,190 ms.
- Mediana O3: 392,939 ms.
- Przyspieszenie: 2,12×.
- Redukcja czasu: 52,84%.

## Eksperyment 2 – profilowanie etapowe

Rozdzielczość: 4096 × 4096.
Maksymalna liczba iteracji: 1000.
Optymalizacja: O3.
Liczba powtórzeń: 1.

- Inicjalizacja: 15,026 ms.
- Obliczenia: 6317,81 ms.
- Zapis obrazu: 762,03 ms.
- Całkowity czas badanych etapów: 7094,87 ms.

## Problemy techniczne

Podjęto dwie próby profilowania za pomocą GNU gprof 2.45.1, również z wyłączonym inliningiem. Obie próby wygenerowały puste raporty. Nie ustalono jednoznacznej przyczyny problemu.

Zastosowano alternatywne profilowanie etapowe za pomocą std::chrono. Metoda pozwala określić koszt poszczególnych etapów, ale nie dokładny udział pojedynczych funkcji.

## Wnioski

Etap obliczeniowy odpowiada za około 89,05% całkowitego zmierzonego czasu. Kolejnym krokiem będzie zbadanie nierównomierności obciążenia obliczeniowego poszczególnych wierszy oraz zrównoleglenie obliczeń za pomocą OpenMP.