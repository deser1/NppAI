# Cały program z polecenia w czacie

Docelowo NppAI ma samodzielnie tworzyć kompletny projekt z opisu użytkownika,
w wybranym języku, z zależnościami i testami. Ta zmiana dodaje **ścieżkę całego
jednoplikowego programu w panelu Notepad++**, a nie nowo wytrenowany model
obsługujący dowolne aplikacje. Projekty wieloplikowe pozostają poza tym trybem.

W polu czatu wpisz na przykład:

```text
@program cpp
Napisz kompletny program konsolowy. Wczytaj dwie liczby całkowite ze standardowego wejścia i wypisz ich sumę z końcem linii.
```

Możesz wskazać identyfikator języka, np. `python`, `javascript`, `cpp`, `rust`,
`go` lub `csharp`; `py`, `js`, `c++` są normalizowane. To wskazanie oczekiwanego
języka, nie potwierdzenie, że załadowane wagi potrafią go generować. Panel nie
wymaga pliku `.py` w tym trybie. Model otrzymuje opis, język i żądanie kompletnego
programu z punktem wejścia, bez dopisywania nagłówka funkcji czy gotowego rozwiązania.

Generowany program zastępuje **cały przechwycony dokument**, po podglądzie różnic
i kliknięciu „Zastosuj”. Oryginalny dokument oraz jego treść pozostają bez zmian
podczas generowania. Kontekst starego dokumentu/RAG nie jest dodawany do żądania
nowego programu. Można zatrzymać generowanie i odrzucić propozycję. Zmiana bufora
lub aktywnego dokumentu blokuje zastosowanie starej propozycji.

## Budowanie i sprawdzanie

Walidacja używa osobnego, lokalnego kontenera Docker bez sieci i montowania plików
hosta. Profil kompilacji i testy wejścia/wyjścia konfiguruje użytkownik — model nie
wybiera poleceń wykonywanych na komputerze. Dodano przykładowe profile dla Pythona,
JavaScriptu, C++ i Rusta; inne języki wymagają własnego profilu i narzędzi w obrazie.
Testy CI tych profili używają **ręcznie napisanych programów**, a nie odpowiedzi
modelu. Nie są pomiarem jakości neuronowego generowania w tych czterech językach.

Zbuduj obraz z `docker/program-validator.Dockerfile`. Ustaw przed uruchomieniem
Notepad++ (przykład PowerShell, ścieżki dostosuj do swojej instalacji):

```powershell
$env:NPPAI_VALIDATION_PYTHON = 'C:\Python312\python.exe'
$env:NPPAI_VALIDATION_IMAGE = 'sha256:TU_PELNY_NIEZMIENNY_ID_OBRAZU'
$env:NPPAI_PROGRAM_PROFILE = 'C:\NppAI\validation\program-profiles\cpp.json'
$env:NPPAI_PROGRAM_TESTS = 'C:\NppAI\validation\program-sum-tests.json'
```

Profil musi odpowiadać językowi z polecenia. Dla powyższego przykładu testy to:

```json
[{"stdin":"2 3\n","stdout":"5\n"},{"stdin":"-4 7\n","stdout":"3\n"},{"stdin":"0 0\n","stdout":"0\n"}]
```

Wyjście porównuje się dokładnie, łącznie z końcami linii. Limity: 1–8 testów,
8 KiB wejścia/oczekiwanego wyjścia, 2 s na uruchomienie, 10 s na budowanie,
30 s łącznie na etap walidacji. Kontener ma 512 MiB pamięci. Kod jest budowany
wewnątrz kontenera, nie na hoście. Potwierdzenie jest związane z konkretnymi,
przechwyconymi profilami/testami. Puste, ucięte i przerwane odpowiedzi nie są
przyjmowane jako kompletne programy. Oba transporty muszą potwierdzić EOS.

Błąd kompilacji albo wynik niezgodny z testami uruchamia maksymalnie dwie próby
poprawy tym samym skonfigurowanym silnikiem/polityką routingu. Awaria infrastruktury,
brak testów czy anulowanie blokują „Zastosuj”. Stary tryb funkcji Python nadal
korzysta z `NPPAI_TEST_CASES` i `sandbox_validate.py`.

## Aktualne ograniczenia modelu

Nie dodano Ollamy ani zewnętrznego modelu. To integracja z własnym NppAI, w tym
z jego własną usługą lokalną. Dotychczasowe wagi `.nppaicode` były trenowane na
małych funkcjach w Pythonie, JavaScripcie i C++; nie na kompletnych projektach.
Ich parser odrzuca inne języki. Obecny protokół generacji nadal ma maksymalnie
512 tokenów (dla modelu bajtowego: 512 bajtów) oraz ograniczone okno kontekstu.
Są to realne blokery większych programów. Ta zmiana **nie usuwa tych ograniczeń**
i nie zmienia wag ani wyniku wcześniejszych bramek jakości.

Przejście podanych testów nie dowodzi poprawności na wszystkich danych ani
spełnienia każdej części opisu. Generowanie dowolnych programów w dowolnym języku
pozostaje nieosiągniętym celem; potrzebne są szerszy protokół projektowy, odpowiednie
własne dane treningowe/wagi i niezależna ocena rzeczywistych projektów.
