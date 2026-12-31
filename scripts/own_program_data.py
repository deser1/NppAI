"""Own authored control-flow and held-out composition curriculum.

Training renderers live only here; the inference engine never imports this file.
Split is by ordered operation graph, not by renamed copies of the same graph.
"""
import hashlib
import itertools
import json
from scripts.own_code_data import reference

LANGUAGES=('python','javascript','cpp')
PRIMITIVES=('add','subtract','multiply','maximum')
HELD_OUT=(('add','multiply'),('subtract','maximum'),('multiply','add'),('maximum','subtract'))
DESCRIPTIONS={
 'minimum':('Return the smaller integer.','Choose the minimum of the two integers.','Zwróć mniejszą liczbę całkowitą.','Wybierz minimum dwóch liczb.'),
 'absolute_difference':('Return the absolute difference of the integers.','Return the nonnegative distance between the integers.','Zwróć wartość bezwzględną różnicy liczb.','Oblicz nieujemną odległość między liczbami.'),
 'compare':('Return -1 if a is smaller than b, 1 if larger, otherwise 0.','Compare a with b and return the sign of their difference.','Zwróć -1 gdy a jest mniejsze od b, 1 gdy większe, inaczej 0.','Porównaj a z b i zwróć znak ich różnicy.'),
 'clamp':('Clamp a between zero and the absolute value of b.','Limit a to the inclusive interval from zero to abs(b).','Ogranicz a do przedziału od zera do wartości bezwzględnej b.','Przytnij a do domkniętego przedziału od 0 do abs(b).'),
 'positive_sum':('Add the positive parts of a and b, replacing negatives by zero.','Return max(0,a) plus max(0,b).','Dodaj dodatnie części a i b, zastępując ujemne wartości zerem.','Zwróć sumę max(0,a) i max(0,b).'),
 'integer_average':('Return the average of a and b, truncated toward zero.','Divide the sum by two and discard the fractional part toward zero.','Zwróć średnią a i b, obciętą w kierunku zera.','Podziel sumę przez dwa i odrzuć część ułamkową w kierunku zera.'),
 'sum_range':('Sum all integers from 1 through a; a is between 0 and 12; ignore b.','For 0 <= a <= 12, add the numbers 1 to a inclusively; b is unused.','Zsumuj liczby od 1 do a; a jest od 0 do 12; pomiń b.','Dla 0 <= a <= 12 dodaj kolejne liczby od 1 do a; b jest nieużywane.'),
 'factorial':('Return a factorial for 0 <= a <= 7; ignore b.','Multiply the integers from 1 through a, including both ends; a is 0..7; b is unused.','Zwróć silnię a dla 0 <= a <= 7; pomiń b.','Pomnóż liczby od 1 do a włącznie; a jest od 0 do 7; b jest nieużywane.'),
 'power':('Return a raised to integer power b; a is -6..6 and b is 0..4.','Multiply a by itself b times, using 1 for exponent zero; inputs are small and b is nonnegative.','Zwróć a podniesione do potęgi b; a jest od -6 do 6, b od 0 do 4.','Pomnóż a przez siebie b razy, używając 1 dla wykładnika zero; dane są małe, b nieujemne.'),
 'gcd':('Return the greatest common divisor of the absolute integers, including zeros.','Use Euclidean remainder steps to compute the nonnegative gcd of a and b.','Zwróć największy wspólny dzielnik wartości bezwzględnych a i b, także dla zer.','Oblicz nieujemny NWD a i b kolejnymi resztami dzielenia Euklidesa.'),
 'digit_sum':('Return the sum of decimal digits of abs(a); a is -999..999; ignore b.','Add the decimal digits of the absolute first integer; b is unused.','Zwróć sumę cyfr dziesiętnych abs(a); a jest od -999 do 999; pomiń b.','Dodaj cyfry dziesiętne wartości bezwzględnej pierwszej liczby; b jest nieużywane.'),
 'count_even_range':('Count the even integers between a and b, endpoints included; both are -7..7.','Return how many numbers in the inclusive interval between a and b are divisible by two.','Policz parzyste liczby między a i b, włącznie z końcami; obie liczby są od -7 do 7.','Zwróć liczbę wartości podzielnych przez dwa w domkniętym przedziale między a i b.'),
}
SHORT={
 'add':('add the two arguments','dodać dwa argumenty'),
 'subtract':('subtract the second argument from the first','odjąć drugi argument od pierwszego'),
 'multiply':('multiply the arguments','pomnożyć argumenty'),
 'maximum':('choose the larger argument','wybrać większy argument'),
}


def expected(operation,a,b):
    import math
    return {'minimum':lambda:min(a,b),'absolute_difference':lambda:abs(a-b),'compare':lambda:(a>b)-(a<b),
      'clamp':lambda:min(max(a,0),abs(b)),'positive_sum':lambda:max(a,0)+max(b,0),'integer_average':lambda:int((a+b)/2),
      'sum_range':lambda:sum(range(1,a+1)),'factorial':lambda:math.factorial(a),'power':lambda:a**b,
      'gcd':lambda:math.gcd(a,b),'digit_sum':lambda:sum(int(c) for c in str(abs(a))),
      'count_even_range':lambda:sum(i%2==0 for i in range(min(a,b),max(a,b)+1))}[operation]()


def primitive(op,a,b):
    return {'add':lambda:a+b,'subtract':lambda:a-b,'multiply':lambda:a*b,'maximum':lambda:max(a,b)}[op]()


def cases(operation,development=False):
    values={
      'sum_range':[(0,1),(1,-1),(4,2),(8,0),(12,5)],
      'factorial':[(0,3),(1,-2),(2,1),(5,0),(7,5)],
      'power':[(0,0),(2,3),(-3,3),(4,0),(-2,4)],
      'digit_sum':[(0,1),(7,0),(24,-1),(-95,3),(108,2)],
      'gcd':[(0,0),(0,7),(-12,18),(21,-14),(17,5)],
    }.get(operation,[(0,0),(2,3),(-4,7),(6,-2),(-5,-3)])
    return [dict(args=list(a),expected=expected(operation,*a)) for a in values]


def single_source(language,op):
    py={
      'minimum':'return min(a, b)', 'absolute_difference':'return abs(a - b)',
      'compare':'if a < b:\n    return -1\nif a > b:\n    return 1\nreturn 0',
      'clamp':'return min(max(a, 0), abs(b))','positive_sum':'return max(0, a) + max(0, b)',
      'integer_average':'return int((a + b) / 2)',
      'sum_range':'total = 0\nfor value in range(1, a + 1):\n    total += value\nreturn total',
      'factorial':'result = 1\nfor value in range(1, a + 1):\n    result *= value\nreturn result',
      'power':'result = 1\nfor index in range(b):\n    result *= a\nreturn result',
      'gcd':'x = abs(a)\ny = abs(b)\nwhile y != 0:\n    x, y = y, x % y\nreturn x',
      'digit_sum':'number = abs(a)\ntotal = 0\nwhile number > 0:\n    total += number % 10\n    number //= 10\nreturn total',
      'count_even_range':'count = 0\nfor value in range(min(a, b), max(a, b) + 1):\n    if value % 2 == 0:\n        count += 1\nreturn count',
    }
    js={
      'minimum':'return a < b ? a : b;', 'absolute_difference':'return Math.abs(a - b);',
      'compare':'if (a < b) return -1;\nif (a > b) return 1;\nreturn 0;',
      'clamp':'return Math.min(Math.max(a, 0), Math.abs(b));','positive_sum':'return Math.max(0, a) + Math.max(0, b);',
      'integer_average':'return Math.trunc((a + b) / 2);',
      'sum_range':'let total = 0;\nfor (let value = 1; value <= a; value++) {\n    total += value;\n}\nreturn total;',
      'factorial':'let result = 1;\nfor (let value = 1; value <= a; value++) {\n    result *= value;\n}\nreturn result;',
      'power':'let result = 1;\nfor (let index = 0; index < b; index++) {\n    result *= a;\n}\nreturn result;',
      'gcd':'let x = Math.abs(a);\nlet y = Math.abs(b);\nwhile (y !== 0) {\n    const remainder = x % y;\n    x = y;\n    y = remainder;\n}\nreturn x;',
      'digit_sum':'let number = Math.abs(a);\nlet total = 0;\nwhile (number > 0) {\n    total += number % 10;\n    number = Math.floor(number / 10);\n}\nreturn total;',
      'count_even_range':'let count = 0;\nfor (let value = Math.min(a, b); value <= Math.max(a, b); value++) {\n    if (value % 2 === 0) count++;\n}\nreturn count;',
    }
    cpp={
      'minimum':'return a < b ? a : b;', 'absolute_difference':'int difference = a - b;\nreturn difference < 0 ? -difference : difference;',
      'compare':'if (a < b) return -1;\nif (a > b) return 1;\nreturn 0;',
      'clamp':'int limit = b < 0 ? -b : b;\nif (a < 0) return 0;\nif (a > limit) return limit;\nreturn a;',
      'positive_sum':'return (a > 0 ? a : 0) + (b > 0 ? b : 0);','integer_average':'return (a + b) / 2;',
      'sum_range':'int total = 0;\nfor (int value = 1; value <= a; value++) {\n    total += value;\n}\nreturn total;',
      'factorial':'int result = 1;\nfor (int value = 1; value <= a; value++) {\n    result *= value;\n}\nreturn result;',
      'power':'int result = 1;\nfor (int index = 0; index < b; index++) {\n    result *= a;\n}\nreturn result;',
      'gcd':'int x = a < 0 ? -a : a;\nint y = b < 0 ? -b : b;\nwhile (y != 0) {\n    int remainder = x % y;\n    x = y;\n    y = remainder;\n}\nreturn x;',
      'digit_sum':'int number = a < 0 ? -a : a;\nint total = 0;\nwhile (number > 0) {\n    total += number % 10;\n    number /= 10;\n}\nreturn total;',
      'count_even_range':'int low = a < b ? a : b;\nint high = a > b ? a : b;\nint count = 0;\nfor (int value = low; value <= high; value++) {\n    if (value % 2 == 0) count++;\n}\nreturn count;',
    }
    body={'python':py,'javascript':js,'cpp':cpp}[language][op]
    if language=='python':return 'def process(a, b):\n'+''.join('    '+line+'\n' for line in body.splitlines())
    declaration='function process(a, b)' if language=='javascript' else 'int process(int a, int b)'
    return declaration+' {\n'+''.join('    '+line+'\n' for line in body.splitlines())+'}\n'


def composition_source(language,left,right):
    code=reference(language,left,'first_step','a','b')+'\n'+reference(language,right,'second_step','a','b')+'\n'
    if language=='python':return code+'def process(a, b):\n    return second_step(first_step(a, b), b)\n'
    decl='function process(a, b)' if language=='javascript' else 'int process(int a, int b)'
    return code+decl+' {\n    return second_step(first_step(a, b), b);\n}\n'


def single_row(language,op,wording,leading=0,split='train'):
    pl=wording>=2
    prompt=('Napisz funkcję ' if pl else 'Implement ')+'process(a, b). '+DESCRIPTIONS[op][wording]
    return dict(id=f'{split}-single-{language}-{op}-{wording}-{leading}',kind='single',family=op,
                language=language,function='process',answer=single_source(language,op),cases=cases(op),
                request=dict(prompt=f'@language {language}\n'+' '*leading+prompt,max_new_tokens=512),split=split)


def composition_row(language,left,right,wording,leading=0,split='train'):
    if wording in (0,1):
        prompt=(('Write three functions. ' if wording==0 else 'Create a three-function module. ')
                +'first_step(a, b) must '+SHORT[left][0]+'. second_step(a, b) must '+SHORT[right][0]
                +'. process(a, b) must return second_step(first_step(a, b), b).')
    else:
        prompt=(('Napisz trzy funkcje. ' if wording==2 else 'Utwórz moduł trzech funkcji. ')
                +'first_step(a, b) ma '+SHORT[left][1]+'. second_step(a, b) ma '+SHORT[right][1]
                +'. process(a, b) ma zwrócić second_step(first_step(a, b), b).')
    values=[(0,0),(2,3),(-4,7),(6,-2),(-5,-3)]
    tests=[dict(args=[a,b],expected=primitive(right,primitive(left,a,b),b)) for a,b in values]
    return dict(id=f'{split}-composition-{language}-{left}-{right}-{wording}-{leading}',kind='composition',
                family=left+'-then-'+right,graph=[left,right],language=language,function='process',
                answer=composition_source(language,left,right),cases=tests,
                request=dict(prompt=f'@language {language}\n'+' '*leading+prompt,max_new_tokens=512),split=split)


def banks():
    # Wording 1/3 is unseen during training, independently of composition graph.
    singles=[single_row(l,o,w,shift) for l,o,w,shift in itertools.product(LANGUAGES,DESCRIPTIONS,(0,2),(0,4,8))]
    compositions=[composition_row(l,a,b,w,shift) for l,(a,b),w,shift in itertools.product(LANGUAGES,
                  [p for p in itertools.product(PRIMITIVES,repeat=2) if p not in HELD_OUT],(0,2),(0,4,8))]
    dev_single=[single_row(l,o,w,split='development') for l,o,w in itertools.product(LANGUAGES,DESCRIPTIONS,(1,3))]
    dev_composition=[composition_row(l,a,b,w,split='development') for l,(a,b),w in itertools.product(LANGUAGES,HELD_OUT,(0,2))]
    dev_wording=[composition_row(l,a,b,w,split='development-wording') for l,(a,b),w in itertools.product(LANGUAGES,HELD_OUT,(1,3))]
    return dict(single_train=singles,composition_train=compositions,single_development=dev_single,composition_development=dev_composition,composition_wording_development=dev_wording)


def digest(rows):return hashlib.sha256(json.dumps(rows,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
