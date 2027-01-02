# Uczenie rozpoznawania zadania i generowania programu

NppAI ma z polecenia wywnioskować wymagane działanie, a następnie dobrać i napisać
kod. W tym eksperymencie uczymy **własne wagi** jednocześnie na dwóch zadaniach:
rozpoznawaniu klasy obliczenia oraz generowaniu kompletnego programu konsolowego
z wejściem/wyjściem. Nie dodano zewnętrznego modelu ani reguł wybierających gotowy kod.

## Co dokładnie jest uczone

Zbiór obejmuje 12 znanych rodzin obliczeń liczbowych w Pythonie, JavaScripcie i C++.
To rozpoznawanie zamkniętego zestawu zadań; nie pełne rozumienie dowolnego polecenia,
dobór dowolnej biblioteki ani automatyczny wybór języka, gdy użytkownik go nie podał.
Klasyfikator wymusza jedną z 12 etykiet również dla zadania spoza zakresu — dlatego
nie jest wdrażany jako produkcyjny router. Pewność/odrzucanie nieznanych zadań nie
zostały skalibrowane.

Dane: 576 widoków treningowych kompletnych programów, 72 widoki rozwojowe oraz
72 nowe widoki opisów odłożone przed treningiem. Widoki językowe są skorelowane;
nowy zbiór zawiera 24 opisy dla tych samych 12 algorytmów, a nie 72 niezależne nowe
algorytmy. Opisy rozwojowe były ujawnione we wcześniejszym v3. Dotychczasowe funkcje
i kompozycje są odtwarzane podczas treningu i sprawdzane osobno jako regresje.

Programy czytają dwie liczby całkowite ze stdin i wypisują wynik z końcem linii.
Formularz polecenia jest zgodny z sufiksem trybu `@program` w panelu. Wyjściowy kod
nadal ma zmieścić się w 512 bajtach, a pełna sekwencja w 1024 tokenach bajtowych.
Referencje/generatory korpusu są używane wyłącznie w treningu i ocenie.

## Porównanie dwóch wariantów

- `detached`: generator uczy się kodu. Osobna głowica uczy się tych samych etykiet
  na odłączonych reprezentacjach polecenia; jej gradient nie zmienia generatora.
- `joint`: ta sama głowica i przykłady, lecz gradient rozpoznawania zadania także
  aktualizuje reprezentacje generatora.

Inicjalizacja, próbki i liczba aktualizacji są takie same: 2048 aktualizacji,
12 przykładów na batch (6 kompletnych programów, 2 stare pojedyncze funkcje,
2 stare kompozycje i 2 wcześniejsze przykłady v1), seed 419. Własny model v2 jest
powiększany z 64 do 96 kanałów tak samo jak w v3. Udział straty rozpoznawania to
0.25, a optymalizator i harmonogram są zapisane w zamrożonym protokole.

Głowica widzi reprezentację na końcu **samego polecenia**, przed pierwszym bajtem
odpowiedzi. Przyczynowa maska uwagi uniemożliwia odczyt późniejszego kodu. Test
zmienia całe dopełnienie i sprawdza niezmienność cech używanych do rozpoznania.

Przewidziana etykieta **nie wybiera ani nie renderuje programu**. Odpowiedź jest
zwykłym surowym generowaniem autoregresyjnym własnego NppAI. Dzięki temu osobno
mierzymy poprawne rozpoznanie zadania, działający program oraz przypadki poprawnego
rozpoznania zakończone błędnym kodem. Głowica jest artefaktem badawczym; serwer/DLL
nie potrzebuje jej do wczytania zgodnych wag `.nppaicode`.

## Ocena i bramka

Oba modele są zamrażane przed oceną. Każdy z trzech modeli (stary v2, `detached`,
`joint`) generuje 444 odpowiedzi: 264 wcześniejsze przypadki, 36 sond treningowych
programów, 72 opisy rozwojowe i 72 nowe opisy. Kod wykonuje się wyłącznie w
odizolowanym lokalnym Dockerze. Wzorcowe programy oraz celowo błędne odpowiedzi
kontrolują walidator; oczekiwany stdout pozostaje poza kontenerem programu.

Wymagania dla obu nowych zbiorów: co najmniej 54/72 działające programy,
60/72 poprawnych etykiet zadania, 18/24 działające programy w każdym języku oraz
zachowanie wszystkich poprzednio przechodzących przypadków v2. Żadna waga nie jest
promowana automatycznie, również po przejściu bramki. Potrzebna byłaby kolejna,
niezależna ocena szerszych projektów i nieznanych zadań.

Workflow `Own task intent and complete programs v4` zapisuje wagi generatorów,
głowice, pełne odpowiedzi, przewidywane etykiety, ślad treningu, harmonogram,
hashe źródeł i werdykt. Zielony workflow oznacza ukończony pomiar; werdykt jakości
jest osobnym polem w raporcie.

Ta praca nie zmienia panelu, domyślnego modelu ani wcześniejszych wyników v3.
Generowanie dowolnych programów i wybór dowolnego języka/bibliotek pozostają celem,
a nie potwierdzoną funkcją.
