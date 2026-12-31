"""Own vocabulary grounding and contrastive TRAIN pairs; inference never imports this."""
import copy
import itertools
import re
from scripts.own_program_data import (single_source,cases,composition_source,composition_row,
    HELD_OUT,PRIMITIVES,LANGUAGES,digest)

# New authored paraphrases, not the exposed v2 development rows.
PHRASES={
 'minimum':(('Compute the minimum, meaning the lower input value.','Pick the smaller input and give it back.','Choose the lower number from a and b.','Find which input has the lesser value.'),
            ('Oblicz minimum, czyli niższą wartość argumentu.','Wybierz mniejszy argument i oddaj go.','Znajdź niższą z liczb a i b.','Podaj argument o mniejszej wartości.')),
 'absolute_difference':(('Compute the distance between a and b without its sign.','Find the magnitude of the difference a minus b.','Use absolute value on the subtraction of the inputs.','Give the nonnegative gap between the input integers.'),
            ('Oblicz odległość między a i b bez znaku.','Znajdź moduł różnicy a minus b.','Zastosuj wartość bezwzględną do różnicy argumentów.','Podaj nieujemną różnicę odległości liczb.')),
 'compare':(('Give -1, 0 or 1 according to whether a is below, equal to or above b.','Compute the sign of a minus b, using three possible integer results.','Determine comparison order: less is -1, equal is 0, greater is 1.','Return an integer comparison of the first input with the second.'),
            ('Podaj -1, 0 lub 1 zależnie od tego, czy a jest poniżej, równe lub powyżej b.','Oblicz znak różnicy a i b jako jeden z trzech wyników.','Porównanie: mniejsze daje -1, równe 0, większe 1.','Zwróć całkowitoliczbowe porównanie pierwszego argumentu z drugim.')),
 'clamp':(('Restrict the first value to 0..abs(b), including both boundaries.','Clamp the first number to a lower limit of zero and upper limit abs(b).','Replace a below zero by zero, and a above abs(b) by abs(b).','Keep a inside the closed interval [0, abs(b)].'),
          ('Ogranicz pierwszą wartość do 0..abs(b), włącznie z granicami.','Przytnij pierwszą liczbę do dolnego limitu zero i górnego abs(b).','Zastąp a poniżej zera zerem, a powyżej abs(b) wartością abs(b).','Utrzymaj a w domkniętym zakresie [0, abs(b)].')),
 'positive_sum':(('Sum the inputs after discarding each negative part.','Replace each negative input with zero and add the resulting numbers.','Add max(a,0) to max(b,0).','Use zero for negative arguments before computing their total.'),
                 ('Zsumuj argumenty po odrzuceniu ich ujemnych części.','Zastąp każdy ujemny argument zerem i dodaj wyniki.','Dodaj max(a,0) do max(b,0).','Przed obliczeniem sumy użyj zera zamiast wartości ujemnych.')),
 'integer_average':(('Compute the arithmetic mean and truncate it toward zero.','Add the inputs, halve the total, then drop the fractional part toward zero.','Find half of a plus b with integer truncation, not floor rounding.','Take the average as a signed integer by truncating toward zero.'),
                    ('Oblicz średnią arytmetyczną i obetnij ją w kierunku zera.','Dodaj argumenty, podziel sumę na pół i odrzuć część ułamkową w kierunku zera.','Znajdź połowę sumy a i b z obcięciem całkowitym, nie zaokrągleniem w dół.','Podaj średnią jako liczbę całkowitą po obcięciu do zera.')),
 'sum_range':(('Compute the total of 1,2,...,a; assume 0 <= a <= 12 and ignore b.','Accumulate consecutive integers from one to a inclusive; a is 0..12, b is unused.','For a in 0..12, find the triangular sum of all integers through a; ignore b.','Use a loop to add every integer from 1 to a, for a <= 12; b has no effect.'),
              ('Oblicz sumę 1,2,...,a; zakładamy 0 <= a <= 12, pomiń b.','Akumuluj kolejne liczby od jeden do a włącznie; a jest 0..12, b nieużywane.','Dla a w 0..12 oblicz sumę trójkątną liczb do a; pomiń b.','Pętlą dodaj każdą liczbę od 1 do a, gdzie a <= 12; b nie wpływa na wynik.')),
 'factorial':(('Find factorial a, the product 1*2*...*a, with zero factorial one; a is 0..7, ignore b.','Use a product accumulator for the integers one through a; 0 <= a <= 7; b is unused.','For a between zero and seven, compute a! and do not use b.','Compute the factorial with a loop multiplying each integer through a; a <= 7, b unused.'),
              ('Znajdź silnię a, iloczyn 1*2*...*a, dla zera wynik 1; a jest 0..7, pomiń b.','Akumuluj iloczyn liczb od jeden do a; 0 <= a <= 7; b nieużywane.','Dla a od zera do siedmiu oblicz a! bez użycia b.','Oblicz silnię pętlą mnożącą liczby do a; a <= 7, b nieużywane.')),
 'power':(('Compute a to the power b by repeated multiplication; a is -6..6 and b is 0..4.','Use b as a nonnegative exponent of base a; return one at exponent zero; inputs are small.','Find a**b for a in -6..6 and b in 0..4 without using b as a multiplier.','Raise the first input to the second input as an integer exponent; b <= 4 and b >= 0.'),
          ('Oblicz a do potęgi b powtarzanym mnożeniem; a jest -6..6, b jest 0..4.','Użyj b jako nieujemnego wykładnika podstawy a; dla zera oddaj jeden; dane są małe.','Znajdź a**b dla a w -6..6 i b w 0..4, bez traktowania b jako mnożnika.','Podnieś pierwszy argument do potęgi drugiego jako wykładnika całkowitego; 0 <= b <= 4.')),
 'gcd':(('Find gcd(a,b), the greatest common divisor, using absolute input values.','Apply the Euclidean algorithm: take remainders until the second value is zero.','Calculate a nonnegative greatest common divisor with repeated division remainders.','Use Euclid on abs(a) and abs(b); the gcd of zero and zero is zero.'),
        ('Znajdź NWD(a,b), największy wspólny dzielnik, dla wartości bezwzględnych.','Zastosuj algorytm Euklidesa: bierz reszty aż druga wartość wyniesie zero.','Oblicz nieujemny największy wspólny dzielnik kolejnymi resztami dzielenia.','Użyj Euklidesa dla abs(a) i abs(b); NWD zera i zera to zero.')),
 'digit_sum':(('Add up all decimal digits of the absolute input a; abs(a) <= 999 and b unused.','Repeatedly take the last base-ten digit of abs(a) and sum the digits; ignore b.','Find the decimal digit total of a without its sign; a is -999..999; do not use b.','Strip decimal digits by integer division by ten and add their remainders; ignore b.'),
              ('Dodaj wszystkie cyfry dziesiętne wartości abs(a); abs(a) <= 999, b nieużywane.','Pobieraj ostatnią cyfrę dziesiętną abs(a) i sumuj cyfry; pomiń b.','Znajdź sumę cyfr dziesiętnych a bez znaku; a jest -999..999; nie używaj b.','Usuwaj cyfry dzieleniem całkowitym przez dziesięć i sumuj reszty; pomiń b.')),
 'count_even_range':(('Count values divisible by two in the closed interval from min(a,b) to max(a,b); inputs -7..7.','Include both interval endpoints and count even integers; a,b are -7..7.','Visit all integers between the inputs and count those whose remainder modulo two is zero.','Find the count of even numbers in the inclusive ordered input range, for inputs -7..7.'),
                     ('Policz wartości podzielne przez dwa w domkniętym przedziale min(a,b)..max(a,b); dane -7..7.','Uwzględnij oba końce przedziału i policz parzyste liczby całkowite; a,b są -7..7.','Przejdź wszystkie liczby między argumentami i policz te z resztą modulo dwa równą zero.','Znajdź liczbę parzystych wartości w domkniętym uporządkowanym zakresie argumentów -7..7.')),
}
SHORT={
 'add':(('add both inputs','return the sum of the two arguments'),('dodać oba argumenty','zwrócić sumę dwóch argumentów')),
 'subtract':(('subtract the second input from the first','compute the first input minus the second'),('odjąć drugi argument od pierwszego','obliczyć pierwszy argument minus drugi')),
 'multiply':(('multiply the two input integers','return the product of both arguments'),('pomnożyć dwie liczby wejściowe','zwrócić iloczyn obu argumentów')),
 'maximum':(('return the greater input value','compute the maximum of the two arguments'),('zwrócić większą wartość wejściową','obliczyć maksimum dwóch argumentów')),
}
# Complete these sentences only in evaluation. Vocabulary is grounded by TRAIN.
HELD_PHRASES={
 'minimum':('The required result is the lower of the two values.','Wynikiem ma być minimum, czyli niższa z dwóch wartości.'),
 'absolute_difference':('Give the nonnegative magnitude of a minus b.','Podaj nieujemny moduł różnicy między a i b.'),
 'compare':('Determine whether a is less, equal or greater than b, returning -1,0,1.','Ustal czy a jest mniejsze, równe lub większe od b i podaj -1,0,1.'),
 'clamp':('Use zero and abs(b) as inclusive limits and clip a to that range.','Użyj zera i abs(b) jako domkniętych granic i przytnij a do zakresu.'),
 'positive_sum':('Discard negative parts of each argument and total what remains.','Odrzuć ujemne części obu argumentów i zsumuj pozostałe wartości.'),
 'integer_average':('Give half the total as an integer truncated toward zero.','Podaj połowę sumy jako liczbę całkowitą obciętą w kierunku zera.'),
 'sum_range':('Total every integer from one through a inclusively, where a is 0..12; do not use b.','Zsumuj każdą liczbę od jeden do a włącznie dla a w 0..12; nie używaj b.'),
 'factorial':('For a in 0..7, return the product through a with the factorial-zero result one; b unused.','Dla a w 0..7 zwróć iloczyn do a, a silnię zera ustal na jeden; b nieużywane.'),
 'power':('For a in -6..6 and b in 0..4, use repeated multiplication to raise a to exponent b.','Dla a w -6..6 i b w 0..4 użyj powtarzanego mnożenia do podniesienia a do wykładnika b.'),
 'gcd':('Use Euclidean remainders to find gcd on the absolute values, allowing zeros.','Użyj reszt Euklidesa do znalezienia NWD wartości bezwzględnych, także zer.'),
 'digit_sum':('For abs(a) <= 999, return the total of its base-ten digits and ignore b.','Dla abs(a) <= 999 zwróć sumę jego cyfr dziesiętnych i pomiń b.'),
 'count_even_range':('Visit the inclusive interval between a and b and count integers divisible by two; inputs -7..7.','Przejdź domknięty przedział między a i b i policz liczby podzielne przez dwa; dane -7..7.'),
}
TRAIN_GRAPHS=[p for p in itertools.product(PRIMITIVES,repeat=2) if p not in HELD_OUT]


def single(language,family,natural,index,template,split):
    desc=(PHRASES[family][natural][index] if split=='train' else HELD_PHRASES[family][natural])
    if split=='train':
        prefix=(('Implement process(a, b). ','Create process(a, b) with this requirement: ') if natural==0
                else ('Napisz funkcję process(a, b). ','Utwórz process(a, b) z wymaganiem: '))[template]
    else:prefix='For process(a, b), follow this requirement: ' if natural==0 else 'Dla process(a, b) wykonaj polecenie: '
    return dict(id=f'v3-{split}-single-{language}-{family}-{natural}-{index}-{template}',language=language,family=family,
                function='process',kind='single',answer=single_source(language,family),cases=cases(family),
                request=dict(prompt=f'@language {language}\n'+prefix+desc,max_new_tokens=512))


def composition(language,left,right,natural,i,j,template,split):
    row=composition_row(language,left,right,0,split=split)
    one,two=SHORT[left][natural][i],SHORT[right][natural][j]
    if split=='train':
        opening=(('Create a module of three functions. ','Implement this three-function requirement. ') if natural==0
                 else ('Utwórz moduł trzech funkcji. ','Zaimplementuj to wymaganie trzech funkcji. '))[template]
    else:opening='The required module has three functions. ' if natural==0 else 'Wymagany moduł ma trzy funkcje. '
    if natural==0:prompt=opening+f'first_step(a, b) must {one}. second_step(a, b) must {two}. process(a, b) returns second_step(first_step(a, b), b).'
    else:prompt=opening+f'first_step(a, b) ma {one}. second_step(a, b) ma {two}. process(a, b) zwraca second_step(first_step(a, b), b).'
    row.update(id=f'v3-{split}-composition-{language}-{left}-{right}-{natural}-{i}-{j}-{template}',
               request=dict(prompt=f'@language {language}\n'+prompt,max_new_tokens=512))
    return row


def banks():
    singles=[single(l,f,n,i,t,'train') for l,f,n,i,t in itertools.product(LANGUAGES,PHRASES,(0,1),range(4),(0,1))]
    comp=[composition(l,a,b,n,i,j,t,'train') for l,(a,b),n,i,j,t in itertools.product(LANGUAGES,TRAIN_GRAPHS,(0,1),(0,1),(0,1),(0,1))]
    single_dev=[single(l,f,n,0,0,'heldout') for l,f,n in itertools.product(LANGUAGES,PHRASES,(0,1))]
    comp_dev=[composition(l,a,b,n,1,1,0,'heldout') for l,(a,b),n in itertools.product(LANGUAGES,HELD_OUT,(0,1))]
    return dict(single_train=singles,composition_train=comp,single_heldout=single_dev,composition_heldout=comp_dev)


def foil(row,slot):
    left,right=row['graph'];index=0 if slot==0 else 1
    options=[p for p in TRAIN_GRAPHS if p[index]!=row['graph'][index] and p[1-index]==row['graph'][1-index]]
    for a,b in options:
        other=composition_row(row['language'],a,b,0)
        if [c['expected'] for c in other['cases']]!=[c['expected'] for c in row['cases']]:
            result=copy.deepcopy(row);result.update(answer=composition_source(row['language'],a,b),foil_graph=[a,b]);return result
    raise ValueError('No semantic foil in the TRAIN graph partition')
