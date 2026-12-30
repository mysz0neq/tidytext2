# Analiza sentymentu

## Architektura:
Model opiera się na architekturze Transformer. Po przetworzeniu tekstu przez klasycznego transformera, outputowana macierz staje się inputem do algorytmu Self-attention (macierz K i W), w którym za macierz Q robi wytrenowany token zapytania o sentyment. Wynik jest przetwarzany przez funkcję `tanh` do znormalizowanej skali [-1,1].

## Dane treningowe:
- fiction4sentiment - duńska literatura (głównie baśnie Andersena)
- klej-allegro-reviews - polskie recenzje z serwisu Allegro
- sst5 - recenzje filmowe po angielsku
- emobank - zdania po angielsku stricte do trenowania modeli oceny sentymentu

## Embeddingi:
Za słownik embeddingów wraz z tokenizerem posłużył mi `potion-multilingual-128M`. Dzięki temu model teoretycznie działa w każdym języku.

*Projekt stworzony w celu udowodnienia że dzięki architekturze transformer stworzenie modelu lepszego niż tidytext to kwestia godziny roboty.*
