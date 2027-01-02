"""Authored task-intent and complete stdin/stdout programs; training/evaluation only."""
import itertools
from scripts.own_program_data import LANGUAGES,DESCRIPTIONS,single_source,cases
from scripts.own_semantic_data import PHRASES,HELD_PHRASES
FAMILIES=tuple(DESCRIPTIONS)
SUFFIX='\nReturn only the complete standalone program, including its entry point. No Markdown fences, omitted parts or placeholders.'
# Frozen, newly authored evaluation descriptions. Never selected by the optimizer.
FRESH={
 'minimum':('Given two values, output whichever would come first in ascending numeric order.','Dla dwóch liczb wypisz tę, która pojawiłaby się pierwsza po uporządkowaniu rosnącym.'),
 'absolute_difference':('Output how far apart the two input integers are on the number line, with no minus sign.','Wypisz, o ile jednostek są od siebie oddalone dwie liczby na osi, bez znaku minus.'),
 'compare':('Output negative one, zero or positive one to describe the ordering of a relative to b.','Wypisz minus jeden, zero lub plus jeden, określając położenie a względem b w porządku liczbowym.'),
 'clamp':('Output a if it is in the interval [0,abs(b)], otherwise output the nearer interval endpoint.','Wypisz a, jeśli należy do [0,abs(b)], a poza tym zakresem wypisz bliższy koniec przedziału.'),
 'positive_sum':('Each input contributes its value only when above zero. Output the combined contributions.','Każda liczba wnosi swoją wartość tylko wtedy, gdy jest większa od zera. Wypisz łączny wkład.'),
 'integer_average':('Output the midpoint of the two integers as an integer, discarding the fractional part toward zero.','Wypisz punkt środkowy dwóch liczb jako liczbę całkowitą, odrzucając część ułamkową w stronę zera.'),
 'sum_range':('For a in 0..12, output the accumulated value of every whole number from 1 to a; b is irrelevant.','Dla a w 0..12 wypisz łączną wartość wszystkich kolejnych liczb od 1 do a; b nie ma znaczenia.'),
 'factorial':('For a in 0..7, output how many permutations a distinct objects have; b is irrelevant.','Dla a w 0..7 wypisz, na ile sposobów można ustawić a różnych przedmiotów w kolejce; b nie ma znaczenia.'),
 'power':('For a in -6..6 and b in 0..4, start at one and multiply by a exactly b times; output the final value.','Dla a w -6..6 i b w 0..4 zacznij od jedynki i pomnóż przez a dokładnie b razy; wypisz wynik.'),
 'gcd':('Output the largest common nonnegative divisor of the absolute inputs; for two zeros output zero.','Wypisz największy wspólny nieujemny dzielnik wartości bezwzględnych obu liczb; dla dwóch zer wypisz zero.'),
 'digit_sum':('For abs(a)<=999, output the total formed by adding each decimal digit of a; b is irrelevant.','Dla abs(a)<=999 wypisz łączną wartość otrzymaną przez dodanie każdej cyfry dziesiętnej a; b nie ma znaczenia.'),
 'count_even_range':('For a,b in -7..7, output how many multiples of two lie between the inputs, counting both ends.','Dla a,b w -7..7 wypisz, ile wielokrotności dwójki leży między danymi liczbami, licząc oba końce.'),
}


def program_source(language,family):
    body=single_source(language,family)
    if language=='python':return body+'\nif __name__ == "__main__":\n    a, b = map(int, input().split())\n    print(process(a, b))\n'
    if language=='javascript':return body+'\nconst fs = require("fs");\nconst [a,b] = fs.readFileSync(0,"utf8").trim().split(/\\s+/).map(Number);\nconsole.log(process(a,b));\n'
    if language=='cpp':return '#include <iostream>\n'+body+'\nint main() {\n    int a, b;\n    if (!(std::cin >> a >> b)) return 1;\n    std::cout << process(a, b) << "\\n";\n    return 0;\n}\n'
    raise ValueError('No authored reference for this language')


def row(language,family,natural,index,template,split):
    description=PHRASES[family][natural][index] if split=='train' else (HELD_PHRASES if split=='development' else FRESH)[family][natural]
    starts=(('Write a console program. Read two integers a,b from stdin. ','Create a program reading a,b as two integers from stdin. ') if natural==0 else
            ('Program: wczytaj ze stdin liczby a,b. ','Utwórz program. Ze stdin odczytaj liczby a,b. '))
    prompt=starts[template]+description+(' Print the integer result and a newline.' if natural==0 else ' Wypisz wynik i nową linię.')+SUFFIX
    return dict(id=f'v4-{split}-{language}-{family}-{natural}-{index}-{template}',language=language,family=family,
                request=dict(prompt='@language '+language+'\n'+prompt,max_new_tokens=512),answer=program_source(language,family),
                program_cases=[dict(stdin=f"{c['args'][0]} {c['args'][1]}\n",stdout=str(c['expected'])+'\n') for c in cases(family)])


def banks():
    train=[row(l,f,n,i,t,'train') for l,f,n,i,t in itertools.product(LANGUAGES,FAMILIES,(0,1),range(4),(0,1))]
    dev=[row(l,f,n,0,0,'development') for l,f,n in itertools.product(LANGUAGES,FAMILIES,(0,1))]
    fresh=[row(l,f,n,0,1,'fresh') for l,f,n in itertools.product(LANGUAGES,FAMILIES,(0,1))]
    return dict(program_train=train,program_development=dev,program_fresh=fresh)
