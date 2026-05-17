## Zadanie 2

Na podstawie raportu można stwierdzić, że wystąpił drift danych. Drift został wykryty dla 3 z 5 cech czyli 60% kolumn.
Evidently uznało, że wystąpił drift całego zbioru danych, ponieważ próg driftu wynosi 0.5 a w naszym zbiorze wynosi 0.6.
Drift został wykryty dla cech: feature_1, feature_2 oraz feature_4.
Można wywnioskować, że dane produkcyjne różnią się od danych historycznych, dlatego model powinien być dalej monitorowany.
![](zad2v1.png)
![](zad2v2.png)

## Zadanie 3

Dla zbioru historycznego model uzyskał bardzo dobre wyniki:
- Accuracy: 1.000
- Precision: 1.000
- Recall: 1.000
- F1: 1.000

Dla zbioru produkcyjnego natomiast wyniki były znacznie gorsze:
- Accuracy: 0.213
- Precision: 0.256
- Recall: 0.300
- F1: 0.276

Na podstawie wyników można stwierdzić znaczący spadek jakości modelu na danych produkcyjnych, co najprawdopodobjniej jest
spowodowane wczesniej wykrytym driftem danych.
W takiej sytuacji należy dalej monitorować model, zebrać więcej aktualnych danych i rozważyć ponowne trenowanie modelu.
![](zad3v1.png)
![](zad3v2.png)
![](zad3v3.png)
