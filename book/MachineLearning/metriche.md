---
titolo_ricerca: "Metriche di valutazione: dove il modello sbaglia"
descrizione: "Come si valuta un modello: matrice di confusione, precision e
  recall, curva ROC e AUC, calibrazione, classi sbilanciate e metriche di
  regressione."
---
# Valutare un modello: le metriche

Un modello deve diagnosticare una malattia che colpisce una persona su cento.
Il modello più pigro risponde sempre «sano»: ha ragione nel 99% dei casi, ma
non riconosce un solo malato. Il suo punteggio è quasi perfetto, eppure il
modello è inutile, perché la misura con cui lo si giudica premia qualcosa di
diverso da ciò che interessa. Questa misura è l’**accuratezza** (*accuracy*),
cioè la frazione di risposte giuste: dice quante volte un modello sbaglia, ma
non *dove* sbaglia, e per saperlo servono strumenti più fini.

## La matrice di confusione

La valutazione di un classificatore comincia sempre contando i quattro esiti
possibili di una previsione binaria, cioè di una previsione con due sole
risposte, sì o no.

Delle due risposte, una si chiama **positiva** e l'altra **negativa**. I due
aggettivi non hanno niente a che vedere con «buona» e «cattiva»: positivo è il
caso che si cerca, e quasi sempre è quello sfavorevole. Sono positivi un
incendio, un tumore, una frode; nella diagnosi il malato è il caso positivo e
il sano quello negativo, ed è per questo che un referto medico «positivo» è
una cattiva notizia.

`````{tab} Elementare

Un rilevatore di fumo ha quattro esiti possibili, due giusti e due sbagliati:

- c'è un incendio e l'allarme suona: è un **vero positivo** (VP), e la
  risposta è giusta;
- non c'è nessun incendio ma l'allarme suona: è un **falso positivo** (FP),
  cioè un falso allarme;
- c'è un incendio ma l'allarme resta muto: è un **falso negativo** (FN), il
  caso più pericoloso;
- non c'è nessun incendio e l'allarme tace: è un **vero negativo** (VN), e la
  risposta è giusta.

Questi conteggi, messi in una tabella, formano la matrice di confusione:
dicono quante volte il modello ha dato la risposta giusta (VP e VN) e,
soprattutto, *in che modo* ha sbagliato, se con un falso allarme o con un
incendio mancato. I due errori non hanno mai lo stesso peso.

[Da questi quattro numeri si ricavano tutte le altre misure]{.pt-matita}. La
prima, e la più ovvia, è l'accuratezza, cioè la frazione di risposte giuste:
si sommano i due casi in cui il modello ha ragione (VP e VN) e si divide per
il numero totale delle risposte. Ad esempio, se su cento risposte del
rilevatore novantanove sono giuste, l'accuratezza è del 99%.

Lo stesso calcolo vale quando le risposte possibili sono più di due, ad
esempio silenzio, fumo di padella e incendio vero. La tabella diventa più
grande, ma l'accuratezza resta il numero delle risposte giuste diviso per il
numero di tutte le risposte. È anche la misura di cui è più facile fidarsi a
torto.

`````

`````{tab} Superiore

Consideriamo un problema binario, con una classe *positiva* e una *negativa*.
Ogni predizione cade in una delle quattro celle $\text{VP}$, $\text{FP}$,
$\text{FN}$, $\text{VN}$, e il numero totale degli esempi è
$m = \text{VP}+\text{FP}+\text{FN}+\text{VN}$. [Da questi quattro numeri si
ricava ogni metrica di classificazione]{.pt-matita}. La prima è
l'accuratezza, la frazione di predizioni corrette:

$$
\text{accuratezza} = \frac{\text{VP}+\text{VN}}{\text{VP}+\text{FP}+\text{FN}+\text{VN}} .
$$

Il numeratore è la somma della diagonale della matrice, il denominatore il
totale. Con più di due classi la matrice diventa $K \times K$, e
l'accuratezza resta la somma della diagonale divisa per il totale. Le metriche
che seguono sono invece definite sul caso binario: per estenderle a $K$
classi occorre scegliere come mediarle, e la scelta cambia il risultato.

`````

La tabella che raccoglie i quattro conteggi si chiama **matrice di
confusione** (*confusion matrix*), ed è disegnata in
{numref}`fig-matrice-confusione`.

```{figure} ../figures/matrice-confusione.svg
:name: fig-matrice-confusione
:alt: Matrice due per due; colonne valore reale positivo/negativo, righe predizione positivo/negativo; celle VP, FP, FN, VN.
:width: 75%

La matrice di confusione confronta la predizione del modello con il valore
reale. Sulla diagonale stanno le risposte esatte (i veri positivi e i veri
negativi), fuori dalla diagonale i due tipi di errore (i falsi positivi e i
falsi negativi).
```

Sull'orientamento della tabella non esiste una convenzione universale. In
{numref}`fig-matrice-confusione` le colonne sono il valore reale, le righe la
predizione, e la classe positiva viene per prima, per cui il vero positivo si
trova in alto a sinistra. In `scikit-learn`, invece, entrambe le scelte sono
rovesciate: la verità sta nelle righe, la predizione nelle colonne, e la
classe negativa viene per prima. È bene saperlo prima di leggere quattro
numeri stampati a schermo. Il significato, però, non cambia: sulla diagonale
stanno le risposte giuste, fuori dalla diagonale gli errori.

## Perché l'accuratezza inganna

Torniamo al modello che dice sempre «sano», applicato a 100 pazienti, di cui
99 sani e 1 malato. I suoi conteggi sono $\text{VN}=99$, $\text{FN}=1$ e
$\text{VP}=\text{FP}=0$: l'accuratezza è del 99%, e nessun malato è stato
trovato. In generale, quando le classi sono sbilanciate, cioè una è molto più
frequente dell'altra, [l'accuratezza premia chi predice sempre la classe
maggioritaria]{.pt-matita}. Il motivo è che nell'accuratezza il caso raro pesa
quanto la sua frequenza, qui un centesimo del totale, anche quando è l'unico
che interessa. Servono quindi metriche che guardino separatamente i due tipi
di errore.

## Precision e recall: due domande diverse

La precision e la recall guardano ciascuna uno dei due errori della matrice, e
rispondono a due domande distinte.

`````{tab} Elementare

Un filtro antispam sposta dieci email nel cestino, e otto di queste erano
spam. Otto su dieci è la sua **precision**: quando il filtro dice
«positivo», è la frazione di volte in cui ha ragione. La **recall** (o
*sensibilità*) guarda invece l'altro lato del problema, cioè quanti dei
positivi presenti il filtro riesce a trovare. Ad esempio, un esame medico che
su venti malati ne individua quindici ha una recall di $15/20$.

Le due misure variano in senso opposto. Un medico che non vuole lasciarsi
sfuggire nessun malato diventa sospettoso, e manda a fare gli esami al minimo
dubbio: trova quasi tutti i malati e la recall sale, ma fra le persone
segnalate finiscono anche parecchi sani, e la precision scende. Un collega
che manda a fare gli esami solo i casi evidenti fa il contrario: quando
segnala qualcuno ha quasi sempre ragione, ma parecchi malati escono
dall'ambulatorio senza che nessuno se ne sia accorto. Precision e recall sono
come i due piatti di una bilancia, e a spostare l'equilibrio basta un numero,
la soglia oltre la quale si segnala un caso.

La **F1** è un voto unico che tiene conto di entrambi i piatti, e [resta alto
solo quando sono alti tutti e due]{.pt-matita}. Prendiamo un filtro prudente:
quando cestina un'email ha ragione nove volte su dieci, ma degli spam presenti
ne trova solo quattro su dieci, cioè ha precision $0{,}9$ e recall $0{,}4$. La
sua F1 vale $0{,}55$: si moltiplicano i due valori, si raddoppia il prodotto e
lo si divide per la loro somma, cioè $0{,}72$ diviso $1{,}3$. Si noti che il
risultato non è $0{,}65$, la media dei due valori, ma un numero molto più
vicino al piatto peggiore. Se la recall scendesse a $0{,}1$, la F1
scenderebbe con lei, anche con la precision al massimo.

Il voto si può anche sbilanciare di proposito, dichiarando quante volte un
malato mancato pesa più di un falso allarme. Il voto così costruito premia chi
non si lascia sfuggire nessun malato, e qualche esame prescritto inutilmente
non basta più ad abbassarlo.

Quando le risposte possibili sono più di due, ogni risposta ha il suo voto, e
bisogna decidere come farne la media; la decisione cambia il risultato. Ad
esempio, un rilevatore con tre risposte resta acceso per cento notti in una
casa: in novantaquattro non succede niente, in tre c'è del fumo di padella, in
tre un incendio vero, e il rilevatore risponde sempre «niente». La risposta
«niente» riceve una F1 altissima, $0{,}97$, perché nessuna delle novantaquattro
notti tranquille sfugge al rilevatore, e quella risposta è data a sproposito
soltanto nelle sei notti rimanenti. Le altre due risposte ricevono zero,
perché il rilevatore non le dà mai.

Con la media semplice dei tre voti (la media *macro*) si ottiene $0{,}32$. Se
invece si mettono tutte le risposte in un unico insieme e si dà un voto
all'insieme (la media *micro*), si ottiene $0{,}94$, cioè la frazione di notti
indovinate: l'accuratezza rientra così in una metrica scelta proprio per
evitarla. Pesando infine i tre voti per quanto spesso capita ciascuna
risposta (la media *weighted*), si ottiene $0{,}91$, di nuovo molto vicino
all'accuratezza. L'apparecchio e le cento notti sono gli stessi: cambia
soltanto il modo in cui si combinano i voti.

`````

`````{tab} Superiore

$$
\text{precision} = \frac{\text{VP}}{\text{VP}+\text{FP}}, \qquad
\text{recall} = \frac{\text{VP}}{\text{VP}+\text{FN}} .
$$

La precision penalizza i falsi positivi, perché $\text{FP}$ compare al suo
denominatore; la recall penalizza i falsi negativi, perché al suo denominatore
compare $\text{FN}$. Per combinarle in un solo numero si usa la loro media
armonica, detta $F_1$:

$$
F_1 = 2\cdot\frac{\text{precision}\cdot\text{recall}}{\text{precision}+\text{recall}} .
$$

[La media armonica, a differenza di quella aritmetica, resta bassa se anche
solo uno dei due valori è basso]{.pt-matita}: per avere una buona $F_1$ non
basta eccellere in una sola delle metriche. Quando i due errori non hanno lo
stesso costo si usa una versione più generale, che sposta il peso da una
parte:

$$
F_\beta = (1+\beta^2)\,\frac{\text{precision}\cdot\text{recall}}
{\beta^2\,\text{precision} + \text{recall}},
$$

dove $\beta$ regola il peso della recall rispetto alla precision. In questa
media armonica pesata il reciproco della recall pesa $\beta^2$ volte il
reciproco della precision; di conseguenza, partendo da precision e recall
uguali, con $\beta = 2$ un punto di recall in più vale quattro punti di
precision. La formulazione tradizionale di van Rijsbergen interpreta invece
$\beta$ come il rapporto fra recall e precision al quale i due errori pesano
ugualmente, e in quel senso $\beta = 2$ significa «recall due volte più
importante». Allo stesso $\beta$ corrispondono quindi due letture, e occorre
dichiarare quale si adotta. Per $\beta = 1$ coincidono, e si ritrova la
$F_1$.

Con più di due classi occorre scegliere una media. Precision, recall e
$F_\beta$ presuppongono una classe «positiva», per cui con $K$ classi si
calcolano precision, recall e $F_1$ per ciascuna classe, considerandola di
volta in volta come positiva, e poi si aggregano i risultati. I modi di
aggregarli sono tre, e non sono intercambiabili:

- **micro**: si sommano VP, FP e FN su tutte le classi *prima* di calcolare il
  rapporto. Quando ogni esempio appartiene a una sola classe (etichetta
  singola), la $\text{micro-}F_1$ coincide con l'accuratezza e ne eredita
  tutti i difetti; per questo `classification_report` non stampa nessuna riga
  «micro», e al suo posto scrive `accuracy`.
- **macro**: è la media aritmetica delle $F_1$ delle singole classi. Dà a una
  classe di trenta esempi lo stesso peso di una classe di trentamila, ed è
  quindi la scelta giusta quando contano le classi rare.
- **weighted**: è la media pesata per il numero di esempi di ciascuna classe,
  e per questo è più vicina all'accuratezza.

Consideriamo un caso minimo: tre classi in proporzione $94/3/3$ e un modello
che risponde sempre con la classe frequente, e quindi non trova mai le due
rare. Si ottengono un'accuratezza di $0{,}940$, una micro-$F_1$ di $0{,}940$
(identica), una weighted-$F_1$ di $0{,}911$ e una macro-$F_1$ di $0{,}323$.
Sullo stesso modello, fra l'accuratezza e la media macro ci sono più di
sessanta punti.

`````

Quale metrica privilegiare dipende da quale errore ha le conseguenze peggiori.
Nello screening di una malattia grave, ad esempio, un falso negativo (un
malato dichiarato sano) è inaccettabile, per cui si punta sulla recall e si
accetta qualche falso allarme in più. In un filtro antispam vale il contrario:
un falso positivo manda nel cestino un'email importante, quindi si privilegia
la precision e si tollera che qualche spam passi.

### Perché la media armonica: la catena delle medie

La $F_1$ è una media di precision e recall, ma non la media che si usa di
solito: è la media **armonica**, cioè il reciproco della media dei reciproci.
Di due numeri si possono calcolare più medie (armonica, geometrica,
aritmetica, quadratica), che stanno sempre nello stesso ordine, e la scelta
fra loro decide quanto conti il numero peggiore.

`````{tab} Elementare

Il filtro prudente ha precision 0,9 e recall 0,4. La media che si impara a
scuola, la somma divisa per due, dà 0,65. La media geometrica è invece il
numero che, moltiplicato per sé stesso, dà il prodotto dei due valori: 0,9 per
0,4 fa 0,36, e anche 0,6 per 0,6 fa 0,36, quindi la media geometrica è 0,6.

La media armonica è la F1, e si calcola come due volte il prodotto diviso
per la somma: 0,72 diviso 1,3, cioè 0,55. Sopra tutte sta la media
quadratica, che fa la media dei quadrati e ne prende la radice: 0,81 e 0,16
hanno per media 0,485, e la radice di questa media è poco meno di 0,7, perché
0,7 per 0,7 fa 0,49.

Queste medie stanno sempre in quest'ordine, dall'armonica alla quadratica, e
cadono tutte fra il più piccolo e il più grande dei due numeri. La ragione sta
in ciò che ciascuna fa pesare di più. La quadratica lavora sui quadrati, e nei
quadrati il numero grande diventa ancora più grande; l'armonica lavora sui
reciproci (1 diviso il numero), e nei reciproci è il numero piccolo a
diventare grande. Coincidono soltanto quando i due numeri sono uguali, e più
i due voti sono lontani, più le medie si distanziano fra loro.

Le medie si distinguono anche per l'estremo verso cui pendono. L'aritmetica
non scende mai sotto la metà del voto migliore: un filtro con precision 0,9 e
recall 0,05, che lascia passare diciannove spam su venti, prende 0,475, un
voto che sembra quasi accettabile. L'armonica, invece, pende dall'altra
parte: non scende mai sotto il voto peggiore e non supera mai il suo doppio.
Così, con una recall di 0,4 la F1 non supera 0,8, qualunque sia la precision,
e con una recall di 0,05 non arriva a 0,1: a decidere è il voto peggiore.

Per la F1 l'armonica è la scelta giusta, e la ragione sta nei conteggi. Il
filtro prudente ha cestinato 40 email, di cui 36 erano spam, e gli spam
presenti erano 90: la precision è 36 su 40 e la recall 36 su 90, cioè due
frazioni con lo stesso numeratore e denominatori diversi. La media armonica
lavora sui reciproci, che sono 40 su 36 e 90 su 36. La loro media è 65 su 36,
perché il denominatore resta lo stesso e al numeratore si fa la media dei due
numeri; prendendo di nuovo il reciproco si ottiene 36 su 65.

In generale, con lo stesso numeratore, la media armonica è la frazione che ha
quel numeratore e, al denominatore, la media dei due denominatori. Nel filtro
prudente 36 su 65 è uguale a 72 su 130: al numeratore ci sono gli spam presi,
contati due volte; al denominatore gli stessi spam più tutti gli errori, cioè
i 4 falsi allarmi e i 54 spam mancati. In definitiva, [la F1 è un calcolo
unico sugli stessi casi, e non una media di due voti fatta dopo]{.pt-matita}.

`````

`````{tab} Superiore

Per $a, b > 0$ le medie armonica, geometrica, aritmetica e quadratica

$$
H = \frac{2ab}{a+b}, \qquad G = \sqrt{ab}, \qquad A = \frac{a+b}{2}, \qquad
Q = \sqrt{\frac{a^2+b^2}{2}}
$$

sono i casi $p = -1, 0, 1, 2$ della media di potenza (*power mean*)
$M_p = \big((a^p + b^p)/2\big)^{1/p}$, con la convenzione
$M_0 = \lim_{p\to 0} M_p = G$. La media $M_p$ è non decrescente in $p$, e
tende a $\min(a,b)$ per $p \to -\infty$ e a $\max(a,b)$ per $p \to +\infty$;
ne segue la catena

$$
\min(a,b) \le H \le G \le A \le Q \le \max(a,b),
$$

con uguaglianza in ogni passo se e solo se $a = b$. Per due numeri la catena
si dimostra con due soli quadrati: $A - G = (\sqrt a - \sqrt b)^2/2 \ge 0$ e
$Q^2 - A^2 = (a - b)^2/4 \ge 0$. Inoltre, poiché
$H = 2ab/(a+b) = ab/A = G^2/A$, da $G \le A$ segue $H \le G$.

Per la $F_1$, con $a = P$ la precision e $b = R$ la recall, interessano i due
estremi della catena. Da $H = 2ab/(a+b) \le 2ab/\max(a,b)$ segue
$H \le 2\min(a,b)$, e quindi

$$
\min(P, R) \le F_1 \le 2\min(P, R),
$$

cioè, a meno di un fattore due, la $F_1$ è la peggiore delle due
metriche. La media aritmetica soddisfa invece $A \ge \max(a,b)/2$, e con
$P = 0{,}9$ e $R = 0{,}05$ vale $0{,}475$, contro una $F_1$ di $0{,}095$.

La ragione per scegliere $H$ sta nei conteggi. Precision e recall sono
$\mathrm{VP}/(\mathrm{VP}+\mathrm{FP})$ e
$\mathrm{VP}/(\mathrm{VP}+\mathrm{FN})$, con lo stesso numeratore, e [la media
armonica di due rapporti con lo stesso numeratore è il rapporto con la media
aritmetica dei denominatori]{.pt-matita}:

$$
F_1 = \frac{2\,\mathrm{VP}}{2\,\mathrm{VP} + \mathrm{FP} + \mathrm{FN}} .
$$

La $F_\beta$ è la media armonica pesata:

$$
\frac{1}{F_\beta} = \frac{1}{1+\beta^2}\,\frac1P + \frac{\beta^2}{1+\beta^2}\,\frac1R,
\qquad
F_\beta = \frac{(1+\beta^2)\,\mathrm{VP}}
{(1+\beta^2)\,\mathrm{VP} + \beta^2\,\mathrm{FN} + \mathrm{FP}},
$$

e nella forma con i conteggi i positivi mancati pesano $\beta^2$ volte i falsi
allarmi. Questa forma ha anche il pregio di restare definita dove quella con
$P$ e $R$ non lo è: con $\mathrm{VP} = 0$ dà $0$, mentre $2PR/(P+R)$ con
$P = R = 0$ sarebbe $0/0$. Resta indefinita soltanto quando non ci sono
positivi, né veri né predetti, e in quel caso scikit-learn restituisce il
valore del parametro `zero_division`.

Anche la media geometrica delle stesse due quantità ha un nome: è l'indice di
Fowlkes e Mallows, nato per confrontare due raggruppamenti contando le coppie
di punti messe insieme {cite}`fowlkes1983method`.

`````

Il codice ricostruisce il filtro prudente a partire dai suoi conteggi, calcola
le quattro medie e la $F_1$ di scikit-learn, e verifica la catena e i due
estremi su centomila coppie di numeri estratti a caso.

```python
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

# il filtro prudente: 36 spam presi, 4 email buone cestinate, 54 spam passati
VP, FP, FN, VN = 36, 4, 54, 6
y_vero = np.array([1] * VP + [0] * FP + [1] * FN + [0] * VN)
y_filtro = np.array([1] * VP + [1] * FP + [0] * FN + [0] * VN)
P, R = precision_score(y_vero, y_filtro), recall_score(y_vero, y_filtro)
print(f"precision {P:.2f}, recall {R:.2f}")

medie = {
    "armonica": 2 * P * R / (P + R),
    "geometrica": np.sqrt(P * R),
    "aritmetica": (P + R) / 2,
    "quadratica": np.sqrt((P ** 2 + R ** 2) / 2),
}
print("  ".join(f"{nome} {valore:.4f}" for nome, valore in medie.items()))
print(f"f1_score di scikit-learn: {f1_score(y_vero, y_filtro):.4f}; "
      f"2VP / (2VP + FP + FN) = {2 * VP / (2 * VP + FP + FN):.4f}")
print(f"con recall 0,05: aritmetica {(0.9 + 0.05) / 2:.3f}, "
      f"armonica {2 * 0.9 * 0.05 / (0.9 + 0.05):.3f}")

# la catena e i due estremi su centomila coppie a caso
rng = np.random.default_rng(0)
a, b = rng.uniform(0.001, 1, (2, 100_000))
H, G = 2 * a * b / (a + b), np.sqrt(a * b)
A, Q = (a + b) / 2, np.sqrt((a ** 2 + b ** 2) / 2)
lo, hi, eps = np.minimum(a, b), np.maximum(a, b), 1e-12
catena = np.all((lo <= H + eps) & (H <= G + eps) & (G <= A + eps)
                & (A <= Q + eps) & (Q <= hi + eps))
print(f"min <= H <= G <= A <= Q <= max in tutte: {catena}; "
      f"H <= 2 min: {np.all(H <= 2 * lo + eps)}; "
      f"A >= max / 2: {np.all(A >= hi / 2 - eps)}")
```

```text
precision 0.90, recall 0.40
armonica 0.5538  geometrica 0.6000  aritmetica 0.6500  quadratica 0.6964
f1_score di scikit-learn: 0.5538; 2VP / (2VP + FP + FN) = 0.5538
con recall 0,05: aritmetica 0.475, armonica 0.095
min <= H <= G <= A <= Q <= max in tutte: True; H <= 2 min: True; A >= max / 2: True
```

Le quattro medie escono nell'ordine della catena, e la $F_1$ di scikit-learn
coincide fino alla quarta cifra sia con la media armonica sia con il calcolo
unico sui conteggi. Con la recall a $0{,}05$ la media aritmetica resta vicina
alla metà, mentre l'armonica scende sotto un decimo. Il controllo sulle
centomila coppie non sostituisce la dimostrazione, ma mostra che la catena e i
due estremi valgono anche lontano dall'esempio.

## La curva ROC e l'AUC

Precision e recall dipendono da un numero che non fa parte del modello: la
soglia. Come si è visto con la {doc}`regressione logistica
<apprendimento-supervisionato>`, molti classificatori non restituiscono una
risposta secca, «sì» o «no», ma una probabilità, cioè un numero fra $0$ e $1$.
Sei tu a fissare la soglia oltre la quale il caso viene dichiarato positivo, e
per consuetudine si parte da $0{,}5$.

Spostando la soglia si cambia quindi l'equilibrio fra i due errori senza
modificare il modello. La curva ROC (dall'inglese *receiver operating
characteristic*, un nome ereditato dai radar) mostra in un solo grafico tutti
gli equilibri possibili.

```{figure} ../figures/roc-auc-valutare-a-ogni-soglia.svg
:name: fig-curva-roc
:alt: "Piano con il tasso di falsi positivi in ascissa e il tasso di veri positivi in ordinata. La diagonale rappresenta il caso, con area sotto la curva pari a 0,5. Sopra di essa, la curva di un buon modello con area circa 0,9 si inarca verso l'angolo in alto a sinistra; tre punti segnati lungo la curva corrispondono a soglia alta, media e bassa. L'area sotto la curva è l'AUC."
:width: 76%

Ogni punto della curva corrisponde a una soglia diversa dello stesso modello.
Spostarsi lungo la curva non migliora il modello: cambia soltanto quale dei
due errori si preferisce commettere.
```

La diagonale di {numref}`fig-curva-roc` è la curva che otterrebbe un modello
che risponde a caso, ed è il termine di paragone per tutte le altre. Più la
curva sale verso l'angolo in alto a sinistra, migliore
è il modello. L’**AUC** riduce questo confronto a un solo numero, l'area che
resta sotto la curva, e ha il pregio di riassumere *tutte* le soglie, senza
che se ne debba fissare una.

`````{tab} Elementare

Sposta lentamente la soglia dal valore più basso al più alto, cioè da un
atteggiamento molto sospettoso (segnalo tutto, anche con il $10\%$ di
probabilità) a uno fiducioso (segnalo solo se sono quasi certo). Per ogni
posizione della soglia annoti due numeri, che sono frazioni e non conteggi: la
frazione dei malati che riesci a individuare, su tutti i malati presenti, e la
frazione dei sani che disturbi inutilmente, su tutti i sani presenti. Per
questo sugli assi della figura si legge «tasso»: i due numeri stanno sempre
fra $0$ e $1$.

Unendo i punti ottieni la **curva ROC**. Un modello che distingue bene le due
classi disegna una curva che sale subito verso l'angolo in alto a sinistra,
mentre un modello che risponde a caso segue la diagonale.

L'AUC è l'area sotto quella curva. Il grafico è un quadrato di lato $1$, per
cui l'area totale vale $1$; la diagonale lo divide a metà, e chi risponde a
caso prende quindi $0{,}5$, non $0$. L'AUC è dunque un voto unico fra $0$ e
$1$, in cui $1$ è la separazione perfetta. Il punteggio del caso, però, non
è il minimo. Sotto $0{,}5$ si può scendere, e vuol dire che il modello ha
invertito le due classi: un modello che prende $0{,}2$, letto al contrario,
vale $0{,}8$.

Lo stesso numero si può leggere anche in un secondo modo, più comodo: estrai a
caso un malato e un sano, e guarda a quale dei due il modello ha assegnato il
sospetto più alto. [L'AUC è la frazione di coppie in cui il sospetto più alto
va al malato]{.pt-matita}, con una regola in più per i pari merito, che
valgono mezza vittoria.

I pari merito non sono una rarità: un modello che risponde soltanto «sì» o
«no», senza sfumature, ne produce di continuo. Ad esempio, un modello che
segnala il $70\%$ dei malati e il $20\%$ dei sani vince le coppie in cui il
malato riceve il «sì» e il sano il «no», che sono
$0{,}7 \times 0{,}8 = 0{,}56$, poco più della metà. Le coppie pari (tutti e
due «sì», o tutti e due «no») sono un altro $0{,}38$, e la loro metà porta il
totale a $0{,}75$. Chi dimenticasse i pari merito si fermerebbe a $0{,}56$, e
crederebbe sbagliato il valore calcolato dal computer.

`````

`````{tab} Superiore

La curva ROC (*Receiver Operating Characteristic*) rappresenta il tasso di
veri positivi (*true positive rate*) in funzione del tasso di falsi positivi
(*false positive rate*), al variare della soglia:

$$
\text{TPR} = \frac{\text{VP}}{\text{VP}+\text{FN}} \;(=\text{recall}), \qquad
\text{FPR} = \frac{\text{FP}}{\text{FP}+\text{VN}} .
$$

L'AUC (*Area Under the Curve*) è l'area sottesa alla curva, e assume valori
in $[0,1]$. Ammette una lettura probabilistica: [è la probabilità che il
modello assegni a un positivo scelto a caso uno score più alto che a un
negativo scelto a caso]{.pt-matita}, contando mezzo punto quando i due score
coincidono:

$$
\text{AUC} = P(s^+ > s^-) + \tfrac{1}{2}\,P(s^+ = s^-),
$$

dove $s^+$ è lo score che il modello assegna a un positivo estratto a caso e
$s^-$ quello che assegna a un negativo estratto a caso.

Il termine dei pareggi viene dalla statistica di Mann–Whitney, e non è
trascurabile: gli score pari sono frequenti non appena il modello produce
pochi valori distinti (un albero poco profondo, un punteggio a gradini, un
`predict` secco). Su un classificatore che risponde solo $0$ o $1$, e che
quindi produce moltissimi pareggi, il calcolo si può fare a mano. Se il
classificatore segnala il $70\%$ dei positivi e il $20\%$ dei negativi, la
coppia in cui il positivo riceve lo score più alto ha probabilità
$0{,}7 \cdot 0{,}8 = 0{,}56$, e la definizione senza il mezzo punto si ferma
lì. I pareggi hanno probabilità $0{,}38$, e la loro metà porta il totale a
$0{,}75$, che è il valore restituito da `roc_auc_score`.

Il valore $0{,}5$ corrisponde al caso, il valore $1$ alla separazione
perfetta. A differenza dell'accuratezza, l'AUC non dipende dalla soglia, e
nemmeno dalla prevalenza, cioè dalla frazione di positivi nella popolazione.
TPR e FPR sono infatti frequenze condizionate alla classe vera, e cambiare la
proporzione fra positivi e negativi lascia quindi la curva invariata.

Questa indipendenza è insieme un pregio e un limite, perché la precision invece
ne dipende: $\text{precision} = \pi\,\text{TPR}/\big(\pi\,\text{TPR} +
(1-\pi)\,\text{FPR}\big)$, dove $\pi$ è la prevalenza. Ad esempio, con $\pi =
0{,}01$, un FPR del $5\%$ a recall piena dà una precision di $0{,}17$. Per
questo, su dati molto sbilanciati, si guarda la curva *precision–recall* e il
suo riassunto, l’*average precision* (in scikit-learn
`average_precision_score`): $\text{AP} = \sum_t \big(\text{Rec}_t -
\text{Rec}_{t-1}\big)\,\text{Prec}_t$, dove $\text{Prec}_t$ e $\text{Rec}_t$
sono precision e recall alla $t$-esima soglia. Anche per l'AP un valore più
alto è migliore, ma il termine di paragone è la prevalenza e non $0{,}5$,
perché un modello che risponde a caso ottiene $\text{AP} \approx \pi$.

`````

## Classi sbilanciate: cosa farci

Accorgersi che l'accuratezza inganna non basta: bisogna anche decidere che
cosa fare. Un modello antifrode che non ha mai segnalato una frode ha
un'accuratezza del $99\%$, e finché lo si giudica con quel numero sembra
ottimo.

```{figure} ../figures/classi-sbilanciate.svg
:name: fig-classi-sbilanciate
:alt: "Una griglia di cento punti rappresenta un dataset sbilanciato 99 a 1: novantanove negativi e un solo positivo, evidenziato. Una nota indica che il modello che risponde sempre «negativo» sbaglia soltanto su quell'unico punto, ottenendo il 99% di accuratezza e uno 0% di recall."
:width: 78%

Un solo punto positivo, in mezzo agli altri novantanove. Un modello che lo
ignora sbaglia una volta su cento e sembra ottimo, eppure ha mancato l'unica
cosa che gli era stato chiesto di trovare.
```

{numref}`fig-classi-sbilanciate` mostra perché qui l'accuratezza non serve: è
una media su cento casi, mentre il valore del modello dipende da uno solo.
Precision, recall e F1 guardano quel caso invece della media, ma da sole non
dicono come migliorarle. I rimedi sono quattro, dal più semplice al più
invasivo: cambiare la metrica, spostare la soglia, pesare diversamente le
classi, intervenire sui dati.

`````{tab} Elementare

Ogni mattina, sul tavolo dell'analista che si occupa delle frodi, arrivano le
operazioni che il modello ha segnalato, e l'analista le esamina una per una.

Il primo rimedio non tocca il modello e cambia soltanto il voto: al posto
dell'accuratezza si usano la recall, la F1 e soprattutto la curva
**precision-recall**, che si costruisce come la ROC spostando la soglia, ma
riporta sugli assi la recall e la precision.

Quando lo sbilanciamento è estremo la curva precision-recall è più
informativa, e il tavolo dell'analista mostra perché. La ROC misura i falsi
allarmi rispetto a tutte le operazioni regolari, che sono novantanove su
cento: mille segnalazioni a vuoto su centomila le sembrano un'inezia, mentre
per l'analista sono mille pratiche da aprire a mano. La precision invece
misura i falsi allarmi rispetto alle sole operazioni segnalate, e così il
problema diventa evidente.

Poi viene la soglia. Il modello non risponde «frode» o «niente», ma dà una
probabilità, e il valore $0{,}5$ da cui si parte per consuetudine non è un
valore obbligato. Se la soglia scende a $0{,}2$ arrivano sul
tavolo anche i casi dubbi: il tavolo si riempie, la recall sale e la precision
scende.

Dove mettere la soglia lo decide chi dirige la banca, non lo statistico,
perché la scelta dipende da quanto costa una pratica aperta inutilmente
rispetto a una frode che passa. Il calcolo è semplice. Supponiamo che una
frode mancata costi cento volte un falso allarme, e consideriamo
un'operazione con probabilità di frode $p$. Aprirne la pratica costa un falso
allarme con probabilità $1-p$, mentre lasciarla passare costa cento falsi
allarmi con probabilità $p$. I due costi si pareggiano a $p = 1/101$, quindi
la soglia scende attorno a un sospetto su cento ($0{,}01$), molto lontano
dalla soglia di partenza.

Il calcolo vale finché una risposta giusta non costa e non rende niente, e
allo sportello non è mai così: un prestito concesso a chi poi lo restituisce
rende, e la visita fatta a un sano ha comunque un costo. In questi casi nel
calcolo entra anche la differenza fra il guadagno di una decisione giusta e la
perdita di una sbagliata.

Il terzo rimedio è il peso delle classi. Mentre impara, il modello fa scendere
un numero che misura quanto sbaglia; se una frode mancata pesa cento volte un
falso allarme, quel numero cambia, e con lui cambia ciò che al modello
conviene fare. In scikit-learn si scrive `class_weight="balanced"`, la più
comoda fra le correzioni che intervengono sull'addestramento.

Sul tavolo, però, le percentuali stampate sulle pratiche crescono tutte
insieme: al posto di «quattro su cento» compare «ventotto su cento», mentre le
frodi nel frattempo non sono aumentate. Leggere queste percentuali come
probabilità vere è un errore, e la soglia di un sospetto su cento, applicata a
percentuali gonfiate, cade nel posto sbagliato. Lo stesso gonfiamento,
identico, si ottiene anche duplicando i casi rari.

Solo come quarto rimedio si interviene sui dati. L’*oversampling* aumenta il
numero di esempi rari, duplicandoli oppure creandone di nuovi ma verosimili.
La tecnica più nota si chiama **SMOTE** (è il nome di un metodo, non di un
programma): per creare una frode nuova ne prende due che si somigliano e ne
costruisce una in un punto a caso fra le due. Ad esempio, fra due clienti di
40 e 50 anni può nascerne uno di 43, con gli altri valori spostati della
stessa frazione del percorso (si dice *interpolare*). L’*undersampling* fa il
contrario: scarta operazioni della classe frequente, e così butta via
informazione.

[Le frodi artificiali si aggiungono dopo aver messo da parte le operazioni
con cui si darà il voto, mai prima]{.pt-matita}. Altrimenti le copie di una
stessa frode finiscono metà fra gli esercizi e metà fra le domande d'esame:
all'esame il modello ritrova casi già visti, e prende un voto che non ha
meritato. L'errore non lascia tracce, perché i risultati sembrano in ordine,
e anzi sono migliori del vero.

`````

`````{tab} Superiore

Il primo rimedio riguarda la metrica. Il tasso di falsi positivi
$\text{FPR} = \text{FP}/(\text{FP} + \text{VN})$ ha al denominatore tutti i
negativi; se questi sono molti più dei positivi, il tasso resta piccolo anche
quando i falsi positivi superano di molto i veri positivi. Di conseguenza la
curva ROC si schiaccia contro l'asse verticale e sembra eccellente. La
precision, $\text{VP}/(\text{VP} + \text{FP})$, confronta invece i falsi
positivi con i soli casi segnalati, e dipende dalla prevalenza, che TPR e FPR
ignorano; per questo, con una classe rara, la curva precision-recall e l'AP
sono più informative.

Saito e Rehmsmeier lo mostrano su classificatori simulati: quando il campione
diventa sbilanciato, la ROC e la sua AUC restano identiche, mentre la curva
precision-recall si abbassa {cite}`saito2015precision`.

Fra i metodi di ricampionamento, SMOTE {cite}`chawla2002smote` costruisce
esempi sintetici invece di copiare quelli esistenti. Parte da un esempio
$\mathbf{x}_i$ della classe rara, sceglie a caso uno dei suoi $k$ vicini più
prossimi nella stessa classe, $\mathbf{x}_{\text{nn}}$, e genera

$$
\tilde{\mathbf{x}} = \mathbf{x}_i + \lambda\,(\mathbf{x}_{\text{nn}} - \mathbf{x}_i),
$$

con $\lambda$ estratto uniformemente fra $0$ e $1$ e uguale per tutte le
coordinate: il nuovo esempio è un punto a caso sul segmento che unisce i due.
Le copie esatte restringono la regione di decisione della classe rara attorno
ai punti già visti, che il modello impara a memoria; i punti interpolati,
invece, la estendono allo spazio compreso fra un esempio raro e l'altro.

[Il ricampionamento va applicato solo al training set, dentro la
cross-validation]{.pt-matita}. Se si ricampiona prima della suddivisione dei
dati, copie sintetiche dello stesso positivo finiscono sia nel training set
sia nel validation set: il modello riconosce esempi che ha già visto, e la
stima delle prestazioni diventa ottimistica senza che nulla lo segnali.

In pratica si usa la libreria imbalanced-learn, che offre sia
un'implementazione di SMOTE sia una `Pipeline` compatibile con scikit-learn:
il campionatore va inserito in questa pipeline, invece di essere applicato al
dataset in anticipo. Serve la pipeline di imbalanced-learn perché la
`Pipeline` di scikit-learn, da sola, non ammette passi che cambiano il numero
di esempi.

Il ricampionamento, inoltre, distorce le probabilità predette: un modello
addestrato su dati riequilibrati stima $P(y=1\mid x)$ rispetto alla
distribuzione riequilibrata, non a quella reale. I pesi di classe non sono
un'alternativa, perché producono la stessa distorsione: contano la classe
rara più di quanto sia frequente. Lo mostra la tabella «come esce»
dell'esempio sulla calibrazione: con `class_weight="balanced"` la probabilità
media prevista è del $28{,}3\%$, contro una prevalenza del $4{,}2\%$, mentre
un modello addestrato senza correzioni riproduce in media la prevalenza.

Duplicare i positivi fino a pareggiare le due classi gonfia le probabilità
nello stesso modo, e le due correzioni diventano indistinguibili. Se servono
probabilità calibrate, ad esempio per una soglia basata sui costi o per
combinarle con altre stime, il modello va comunque ricalibrato; in
alternativa si rinuncia alla correzione, lasciando il modello così com'è, e si
sposta la soglia in base ai costi.

Quando i costi sono noti, il criterio corretto è minimizzare il costo atteso,
non massimizzare la $F_1$. Siano $c_{\text{FN}}$ e $c_{\text{FP}}$ i costi dei
due errori, e sia pari a zero il costo delle due decisioni corrette. Indicata
con $\hat p$ la probabilità di essere positivo stimata dal modello, presa come
se fosse quella vera, prevedere «positivo» costa in media
$(1-\hat p)\,c_{\text{FP}}$, mentre prevedere «negativo» costa
$\hat p\,c_{\text{FN}}$. Conviene prevedere «positivo» quando il primo costo è
minore del secondo, cioè per $\hat p > \tau^\star$, con

$$
\tau^\star = \frac{c_{\text{FP}}}{c_{\text{FP}} + c_{\text{FN}}} ,
$$

che vale solo se $\hat p$ è calibrata (e un modello ricampionato o pesato non
lo è). Ad esempio, per $c_{\text{FN}} = 100\,c_{\text{FP}}$ la formula dà
$\tau^\star \approx 0{,}01$, molto lontano dal valore predefinito $0{,}5$.

L'ipotesi che le decisioni corrette non costino niente è quasi sempre falsa
nei domini in cui serve una soglia: un fido concesso a chi lo restituisce
*rende*, e uno screening negativo fatto a un sano *costa* comunque la visita.
Nel caso generale {cite}`elkan2001foundations`, detto $c_{ij}$ il costo di
predire $i$ quando la classe vera è $j$, la soglia è

$$
\tau^\star = \frac{c_{10}-c_{00}}{(c_{10}-c_{00}) + (c_{01}-c_{11})},
$$

e la formula precedente ne è il caso particolare $c_{00} = c_{11} = 0$.
Contano quindi le *differenze* fra il costo di una decisione sbagliata e
quello della decisione corretta, non i soli costi degli errori, e in un
calcolo economico vanno considerati anche i ricavi.

`````

## Quando il modello dice novanta: la calibrazione

Sul tavolo dell'antifrode arriva un'operazione a cui il modello ha assegnato
una probabilità di frode del novantaquattro per cento. L'analista la esamina,
e non trova nessuna frode. Il modello ha sbagliato? No: dire «novantaquattro
su cento sono frodi» vuol dire anche «sei su cento sono regolari», e
quell'operazione può essere una delle sei. In generale, una singola
affermazione probabilistica non si può smentire.

[L'unica cosa che si può mettere alla prova è il gruppo]{.pt-matita}. Si
prendono tutte le operazioni segnate attorno al novantaquattro, si esaminano
e si contano le frodi: se sono novantaquattro su cento, il numero dichiarato
era corretto; se sono sessanta, il modello era troppo sicuro di sé.

La corrispondenza fra la probabilità dichiarata e la frequenza osservata si
chiama **calibrazione**. I pesi di classe e la duplicazione dei casi rari la
compromettono, perché gonfiano tutte le probabilità insieme: dopo questi due
rimedi, quindi, il modello va ricalibrato.

`````{tab} Elementare

Alla fine del mese, sul tavolo dell'antifrode si è accumulato un mazzo di
operazioni chiuse, di cui ormai si conosce l'esito. Per giudicare le
probabilità che il modello aveva dato, si divide il mazzo in dieci cassetti,
uno per ogni decimo della scala.

Nel primo cassetto finiscono le operazioni segnate sotto il dieci per cento,
nell'ultimo quelle sopra il novanta. Dieci cassetti sono una scelta
dell'analista, non una regola: con cinque cassetti si vedono meno dettagli,
con cinquanta ciascun cassetto resta quasi vuoto e i numeri oscillano molto.

Poi, cassetto per cassetto, si scrivono affiancati due numeri: la media delle
probabilità dichiarate dal modello e la frazione di frodi effettivamente
presenti. Se le due colonne si somigliano il modello è onesto; dove si
allontanano, si vede di quanto e in quale verso.

Per ottenere un voto unico si calcola in ogni cassetto la distanza fra le due
colonne, la si moltiplica per la frazione del mazzo che quel cassetto
contiene, e si sommano i dieci prodotti. Ad esempio, nell'ultimo cassetto la
distanza è $0{,}937 - 0{,}613 = 0{,}324$, e il cassetto contiene $181$
operazioni su $7500$: il suo contributo al voto è $0{,}324 \times 181 / 7500$,
cioè meno di un centesimo. In questo modo un cassetto con duemila operazioni
pesa più di uno con dieci. Il risultato è un numero fra zero e uno, e più è
piccolo, meglio è.

Per correggere il modello non occorre riaddestrarlo: basta costruire una
**tavola di conversione**. Si prende un secondo mazzo di operazioni chiuse,
che il modello non ha mai visto; se fossero le stesse su cui ha imparato, gli
si chiederebbe di correggere il proprio compito con le risposte in mano. Si
guarda cassetto per cassetto quanto il modello sbaglia, e si scrive la regola
che porta la probabilità dichiarata su quella vera: dove il modello dice
novantaquattro, l'ultimo cassetto mostra che le frodi erano sessantuno, e
nella tavola si scrive sessantuno.

La tavola può avere due forme. La prima è una curva liscia con due numeri da
imparare, uno che allarga o restringe la scala e uno che la sposta tutta verso
l'alto o verso il basso (ne esiste anche una versione ridotta, con il solo
primo numero). La seconda è una scaletta libera di salire come vuole, purché
salga sempre. La scaletta si adatta meglio ai dati, ma se le operazioni su cui
la si impara sono poche ne copia le coincidenze invece della regola, e allora
è preferibile la curva.

Il pregio della conversione è che non cambia l'ordine: un'operazione che stava
sopra un'altra resta sopra. Cambiano i numeri ma non la graduatoria, e tutto
ciò che si giudicava sulla graduatoria (la curva ROC, l'area sotto di essa)
resta identico. Per la scaletta, però, c'è una riserva: poiché è fatta di
gradini, due operazioni un po’ diverse possono finire sullo stesso gradino e
diventare pari merito, e i pari merito nella graduatoria contano mezzo punto
ciascuno.

La calibrazione, da sola, non basta però come voto. Un modello che a ogni
operazione risponde «quattro su cento», sempre lo stesso numero, mette tutte
le operazioni in un cassetto solo, e in quel cassetto i numeri corrispondono,
perché le frodi sono il quattro per cento. Il modello è calibrato quasi alla
perfezione, eppure è del tutto inutile, perché non distingue un'operazione
dall'altra. Onestà e capacità di distinguere sono quindi due qualità
separate: la prima è il minimo che si pretende, la seconda è quella che rende
utile il modello.

`````

`````{tab} Superiore

Un modello che produce $\hat{p}(\mathbf{x}) \in [0,1]$ è calibrato se

$$
P\big(y = 1 \;\big|\; \hat{p}(\mathbf{x}) = q\big) = q
\qquad \text{per ogni } q \in [0,1] .
$$

Osserviamo che, quando il punteggio è continuo, la condizione riguarda un
evento di probabilità nulla, e che comunque, su un campione finito, per
ciascun valore di $q$ ci sarebbero pochissimi casi. La calibrazione si stima
quindi per gruppi: si partiziona $[0,1]$ in $M$ intervalli, e in ciascuno si
confrontano la confidenza media $\bar{p}_b$ e la frequenza osservata
$\bar{y}_b$.

Il grafico delle coppie $(\bar{p}_b, \bar{y}_b)$ è il **diagramma di
affidabilità** (*reliability diagram*), cioè la rappresentazione grafica
della condizione di calibrazione. DeGroot e Fienberg pongono questa condizione
al centro della valutazione di un previsore, accanto alla capacità di
discriminare {cite}`degroot1983comparison`. Il riassunto in un solo numero è
l’**errore atteso di calibrazione**

$$
\mathrm{ECE} = \sum_{b=1}^{M} \frac{m_b}{m}\,\big|\bar{p}_b - \bar{y}_b\big| ,
$$

dove $m_b$ è il numero di osservazioni cadute nel $b$-esimo intervallo e $m$
il totale. La formula è quella di Naeini e colleghi
{cite}`naeini2015obtaining`; la partizione della scala in intervalli di
uguale ampiezza, usata anche qui come nella maggior parte del deep learning,
è la convenzione di Guo e colleghi {cite}`guo2017calibration`.

L'ECE è una stima distorta in due versi opposti. Con pochi casi per
intervallo, il rumore di conteggio la fa crescere anche su un modello
perfettamente calibrato; con intervalli larghi, invece, la media dentro
l'intervallo può nascondere una miscalibrazione reale. Il valore cambia se si
cambia $M$, o se si passa da intervalli di uguale ampiezza a intervalli di
uguale numerosità; va quindi dichiarato insieme alla sua partizione, altrimenti
non è confrontabile.

Le tre ricalibrazioni a posteriori (*post-hoc*) sono tutte trasformazioni
monotone del punteggio $f(\mathbf{x})$, stimate su un insieme indipendente da
quello di addestramento. Lo **scaling di Platt**
{cite}`platt1999probabilistic` adatta una sigmoide $\sigma(a f + b)$ per
massima verosimiglianza, usando bersagli leggermente smussati:
$(N_++1)/(N_++2)$ al posto di $1$, e simmetricamente per gli zeri. Il metodo
ha due parametri, e quei bersagli sono la sua protezione contro
l'overfitting.

Lo **scaling di temperatura** {cite}`guo2017calibration` ne fissa uno,
$\sigma(f / T)$, e si estende al caso multiclasse dividendo per lo stesso $T$
tutti i punteggi che entrano nella softmax (i *logit*); è la procedura
abituale sulle reti profonde. Non può però correggere uno spostamento
sistematico, perché $\sigma(0/T) = 1/2$ per ogni $T>0$: il centro della scala
è un punto fisso che nessuna temperatura sposta, e il parametro può soltanto
restringere o allargare la scala.

La **regressione isotonica** {cite}`zadrozny2002transforming` cerca invece
una qualunque funzione non decrescente, con l'algoritmo *pool adjacent
violators*. È più espressiva, ma anche più incline all'overfitting quando i
dati di calibrazione sono scarsi.

Quale ricalibrazione serva dipende dalla forma della distorsione.
Niculescu-Mizil e Caruana l'hanno analizzata su dieci algoritmi
{cite}`niculescu2005predicting`. I metodi a massimo margine (SVM, alberi con
boosting) allontanano la massa delle probabilità da $0$ e da $1$, con una
distorsione a forma di sigmoide che lo scaling di Platt corregge. I modelli
che assumono indipendenze irrealistiche la spingono invece verso $0$ e $1$: lì
la sigmoide aiuta ancora, ma ha la forma sbagliata, e non appena ci sono dati
a sufficienza l'isotonica dà risultati migliori. Regressione logistica e
alberi in bagging, d'altra parte, sono già calibrati. Sotto le duecento-mille
osservazioni di calibrazione, la sigmoide supera l'isotonica su tutti e nove i
metodi inclusi nell'analisi delle curve di apprendimento (gli alberi di
decisione ne restano fuori).

Una trasformazione crescente in senso stretto lascia invariato ogni
ordinamento, e quindi non cambia l'AUC; l'isotonica, che è crescente ma non in
senso stretto, può creare pareggi e spostare leggermente l'AUC.

Inoltre, la calibrazione da sola non basta a ordinare i modelli: il predittore
costante $\hat{p} \equiv P(y=1)$, dove $P(y=1)$ è la prevalenza vera, è
calibrato per costruzione e ha AUC $0{,}5$. La formulazione corretta, dovuta a
Gneiting, Balabdaoui e Raftery, chiede di massimizzare la finezza sotto il
vincolo della calibrazione {cite}`gneiting2007probabilistic`.

La **finezza** (*sharpness*) misura quanto le previsioni sono concentrate,
cioè quanta poca incertezza dichiarano, ed è una proprietà delle sole
previsioni; la calibrazione è il vincolo che impedisce di ottenerla mentendo.
Sotto questo vincolo la finezza coincide con la dispersione delle previsioni
attorno alla frequenza di base, ma solo sotto questo vincolo: il modello con i
pesi di classe, ad esempio, si allontana moltissimo dalla frequenza di base, e
quello scostamento misura soltanto la sua distorsione. La {doc}`sezione sulla
validazione delle serie temporali </SerieTemporali/validazione-e-feature>`
usa la stessa coppia di criteri, con i punteggi propri, per le previsioni con
banda.

Il criterio di Gneiting e colleghi si misura con una **regola di punteggio
propria** (*proper scoring rule*), cioè una perdita il cui valore atteso è
minimo solo quando la probabilità dichiarata è quella vera. Le due regole
classiche sono la
log-loss,
$-\frac{1}{m}\sum_i\big[y_i\log\hat{p}_i + (1-y_i)\log(1-\hat{p}_i)\big]$, e il
**punteggio di Brier** {cite}`brier1950verification`,
$\mathrm{BS} = \frac{1}{m}\sum_i(\hat{p}_i - y_i)^2$. Per tutte e due un valore
più basso è migliore, ed entrambe premiano insieme calibrazione e finezza, che
l'ECE e l'AUC misurano separatamente. Raggruppando le previsioni negli stessi
$M$ intervalli dell'ECE, il punteggio di Brier si scompone
{cite}`murphy1973new` in

$$
\mathrm{BS} \approx \underbrace{\sum_{b} \tfrac{m_b}{m}\big(\bar{p}_b -
\bar{y}_b\big)^2}_{\text{affidabilità}} \;-\; \underbrace{\sum_{b}
\tfrac{m_b}{m}\big(\bar{y}_b - \bar{y}\big)^2}_{\text{risoluzione}} \;+\;
\underbrace{\bar{y}\,(1-\bar{y})}_{\text{incertezza}},
$$

dove $\bar{y}$ è la frequenza di base; l'uguaglianza è esatta quando dentro
ogni intervallo la previsione è costante. Il primo termine è l'errore di
calibrazione al quadrato, il secondo misura la capacità di distinguere, il
terzo non dipende dal modello. In particolare, il predittore costante ha il
termine di affidabilità quasi nullo e quello di risoluzione nullo, e fra i
modelli calibrati ottiene il punteggio di Brier più alto.

`````

La prova si fa sul modello riequilibrato con i pesi di classe, in tre passi:
si guardano i dieci intervalli di probabilità (*bin*), si costruisce la
trasformazione di calibrazione su dati mai visti dal modello, e si guardano di
nuovo gli intervalli. Nelle tabelle il numero riassuntivo, che pesa ogni
intervallo per il numero di esempi che contiene, si chiama `ECE`, dall'inglese
*expected calibration error*; più è basso, meglio è.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

# la ricetta dei dati sbilanciati, con più esempi: la trasformazione di
# calibrazione vuole un insieme suo, che il modello non abbia mai visto
X, y = make_classification(n_samples=30000, n_features=10, n_informative=5,
                           weights=[0.966], flip_y=0.01, random_state=0)
X_tr, X_resto, y_tr, y_resto = train_test_split(X, y, test_size=0.5,
                                                random_state=0)
X_cal, X_te, y_cal, y_te = train_test_split(X_resto, y_resto, test_size=0.5,
                                            random_state=0)

def intervalli(p, M=10):         # M intervalli, a fette uguali della scala
    return np.clip((p * M).astype(int), 0, M - 1)

def ece(p, y, M=10):             # distanza media fra il detto e il vero
    c = intervalli(p, M)
    return sum((c == k).mean() * abs(p[c == k].mean() - y[c == k].mean())
               for k in range(M) if (c == k).any())

def tabella(p, y, titolo):
    c = intervalli(p)
    print(f"{titolo:>12s}   quante    detto     vero")
    for k in range(10):
        m = c == k
        if m.sum():
            print(f"     {k / 10:.1f}-{(k + 1) / 10:.1f}   {m.sum():5d}    "
                  f"{p[m].mean():.3f}    {y[m].mean():.3f}")
    print(f"       totale   {len(p):5d}    {p.mean():.3f}    {y.mean():.3f}")

modello = LogisticRegression(max_iter=1000,
                             class_weight="balanced").fit(X_tr, y_tr)
p_cal = modello.predict_proba(X_cal)[:, 1]
p_te = modello.predict_proba(X_te)[:, 1]
tabella(p_te, y_te, "come esce")

# la trasformazione di calibrazione, imparata su dati che il modello non ha visto
al_sicuro = lambda v: np.clip(v, 1e-12, 1 - 1e-12)
logit = lambda v: np.log(al_sicuro(v) / (1 - al_sicuro(v)))
L_cal, L_te = logit(p_cal).reshape(-1, 1), logit(p_te).reshape(-1, 1)
# Platt senza i bersagli ammorbiditi: con 7 500 casi di calibrazione
# la differenza cade alla quarta cifra dell'ECE
convertite = {nome: LogisticRegression(**opz).fit(L_cal, y_cal)
                                        .predict_proba(L_te)[:, 1]
              for nome, opz in (("Platt", {}),
                                ("temperatura", {"fit_intercept": False}))}
convertite["isotonica"] = (IsotonicRegression(out_of_bounds="clip")
                           .fit(p_cal, y_cal).predict(p_te))
print()
tabella(convertite["Platt"], y_te, "con Platt")

print()
print(f"{'grezzo':12s} ECE {ece(p_te, y_te):.4f}   "
      f"AUC {roc_auc_score(y_te, p_te):.4f}")
for nome, conv in convertite.items():
    print(f"{nome:12s} ECE {ece(conv, y_te):.4f}   "
          f"AUC {roc_auc_score(y_te, conv):.4f}")

# il modello onesto e inutile: risponde sempre la frequenza di base
costante = np.full(len(y_te), y_tr.mean())
print(f"{'costante':12s} ECE {ece(costante, y_te):.4f}   "
      f"AUC {roc_auc_score(y_te, costante):.4f}   "
      f"dice {y_tr.mean():.4f}, vere {y_te.mean():.4f}")

# e lo stesso conto con altre partizioni: il voto si muove, e l'ordine pure
print()
for M in (5, 10, 15, 30):
    print(f"con {M:2d} intervalli   Platt {ece(convertite['Platt'], y_te, M):.4f}"
          f"   isotonica {ece(convertite['isotonica'], y_te, M):.4f}")
```

```text
   come esce   quante    detto     vero
     0.0-0.1    2275    0.051    0.005
     0.1-0.2    1481    0.146    0.006
     0.2-0.3     992    0.248    0.006
     0.3-0.4     687    0.348    0.007
     0.4-0.5     548    0.447    0.011
     0.5-0.6     463    0.548    0.054
     0.6-0.7     359    0.647    0.084
     0.7-0.8     311    0.753    0.138
     0.8-0.9     203    0.850    0.345
     0.9-1.0     181    0.937    0.613
       totale    7500    0.283    0.042

   con Platt   quante    detto     vero
     0.0-0.1    6783    0.014    0.013
     0.1-0.2     357    0.144    0.148
     0.2-0.3     104    0.247    0.317
     0.3-0.4      75    0.345    0.427
     0.4-0.5      67    0.446    0.493
     0.5-0.6      41    0.551    0.634
     0.6-0.7      36    0.654    0.778
     0.7-0.8      25    0.747    0.640
     0.8-0.9      11    0.842    0.636
     0.9-1.0       1    0.928    1.000
       totale    7500    0.040    0.042

grezzo       ECE 0.2409   AUC 0.9064
Platt        ECE 0.0047   AUC 0.9064
temperatura  ECE 0.2221   AUC 0.9064
isotonica    ECE 0.0035   AUC 0.9050
costante     ECE 0.0059   AUC 0.5000   dice 0.0364, vere 0.0423

con  5 intervalli   Platt 0.0036   isotonica 0.0033
con 10 intervalli   Platt 0.0047   isotonica 0.0035
con 15 intervalli   Platt 0.0038   isotonica 0.0040
con 30 intervalli   Platt 0.0063   isotonica 0.0055
```

Nella prima tabella le due colonne non si somigliano in nessun intervallo, e
lo scarto va sempre nello stesso verso, con la probabilità dichiarata sopra la
frequenza vera. Ad esempio, dove il modello dichiara il $44{,}7\%$ le frodi
sono l’$1{,}1\%$, e dove dichiara il $93{,}7\%$ sono il $61{,}3\%$.
Sull'intero campione il modello dichiara in media il $28{,}3\%$, mentre le
frodi sono il $4{,}2\%$: è la distorsione introdotta dai pesi di classe.

Nella seconda tabella le stesse due colonne si somigliano quasi ovunque, e la
media dichiarata scende al $4{,}0\%$, contro un $4{,}2\%$ vero. La colonna
delle quantità mostra l'altro effetto della calibrazione: gli intervalli alti
si svuotano (undici operazioni nel penultimo, una nell'ultimo), e lo scarto
più grande che rimane è proprio nel penultimo, $0{,}842$ contro $0{,}636$, su
undici casi.

L'ECE scende da $0{,}2409$ a $0{,}0047$ con il metodo di Platt (una curva
liscia) e a $0{,}0035$ con la regressione isotonica (una funzione a gradini).
Con Platt l'AUC resta $0{,}9064$, identica, perché una trasformazione
crescente non cambia l'ordine; con l'isotonica scende appena, a $0{,}9050$, a
causa dei pari merito che introduce.

Fra $0{,}0047$ e $0{,}0035$, però, non si può scegliere. Rifacendo lo stesso
calcolo con cinque, quindici e trenta intervalli, i due valori cambiano
entrambi, e con quindici intervalli l'ordine si rovescia ($0{,}0038$ contro
$0{,}0040$). A questa distanza dallo zero l'ECE misura anche il rumore del
conteggio, e non solo il modello. Per questo, sotto una certa soglia, le due
calibrazioni vanno dichiarate equivalenti, e il valore dell'ECE si riporta
sempre insieme al numero di intervalli con cui è stato calcolato.

Lo scaling di temperatura, la versione con un solo parametro, è la procedura
standard sulle reti del {doc}`capitolo sulle reti neurali
</RetiNeurali/overview>` e dei capitoli successivi, ma qui non serve quasi a
niente ($0{,}2221$ contro $0{,}2409$). Il motivo è che la temperatura può
soltanto restringere o allargare la scala delle probabilità, mentre il difetto
era uno spostamento dell'intera scala, e per correggerlo serve il secondo
parametro.

Il modello costante, che risponde $0{,}0364$ a qualunque operazione, ottiene
un ECE di $0{,}0059$: è calibrato quaranta volte meglio del modello di
partenza, ma ha un'AUC di $0{,}5000$, cioè non distingue niente. Quel
$0{,}0059$ coincide con $0{,}0423 - 0{,}0364$, la distanza fra ciò che il
modello dichiara e la frequenza vera: con un solo intervallo occupato, l'ECE è
quella sottrazione e nient'altro. Il valore è dello stesso ordine di grandezza
di quelli dei due modelli ricalibrati ($0{,}0047$ e $0{,}0035$), che il cambio
di partizione ha dichiarato indistinguibili fra loro. In definitiva, la sola
calibrazione non separa il modello utile da quello che non distingue niente.

Con le probabilità ricalibrate si può calcolare la soglia che pareggia i
costi, come quella dell'antifrode, e il risultato vale entro il rumore di
stima che il cambio di partizione ha mostrato.

## Quando il target è un numero: le metriche di regressione

Se il modello non classifica ma prevede una quantità continua, come il prezzo
di una casa o la temperatura di domani, la matrice di confusione non serve:
contano gli scarti fra il valore previsto $\hat{y}$ e il valore reale $y$. Il
valore $y$ che il modello deve riprodurre si chiama **target** (parola inglese
per «bersaglio»), o anche etichetta.

`````{tab} Elementare

Le misure più usate sono tre, e le prime due hanno sigle inglesi. Il **MAE**
(*mean absolute error*, errore medio assoluto) è la media degli errori presi in
valore assoluto, cioè senza segno: dice di quanti euro sbagliamo in media il
prezzo. Il **RMSE** (*root mean squared error*, radice dell'errore quadratico
medio) è simile, ma prima di fare la media eleva al quadrato gli errori, e alla
fine prende la radice quadrata del risultato.

[Il quadrato serve a punire di più gli errori grandi]{.pt-matita}: sbagliare
una volta di $100$ costa $100^2 = 10\,000$, mentre sbagliare due volte di
$50$ costa $50^2 + 50^2 = 5\,000$, cioè la metà, anche se l'errore totale è
lo stesso. La radice serve a riportare il numero nell'unità di partenza,
perché senza di essa avremmo euro al quadrato; per questo MAE e RMSE si
leggono entrambi in euro.

L’**R²**, che si legge «erre quadro», è invece un voto. Vale $1$ se la
previsione è perfetta e $0$ se il modello non fa meglio di chi risponde sempre
con la media di tutti i valori; può anche scendere sotto zero, se il modello
fa peggio di così. Ad esempio, se rispondendo sempre con la media si sbaglia
in media di $40\,000$ € al quadrato e il modello scende a $10\,000$, l'errore
si è ridotto di tre quarti, e l'R² vale $0{,}75$.

Rispetto alle altre due misure, l'R² ha il vantaggio di non dipendere
dall'unità di misura, e quindi non cambia passando dagli euro alle migliaia di
euro. Dipende però da quanto sono dispersi i valori veri nei dati su cui lo si
misura: lo stesso modello dà un R² alto su un campione molto vario e basso su
un campione poco vario, e per questo l'R² non serve a confrontare problemi
diversi.

`````

`````{tab} Superiore

Per $m$ esempi, con predizioni $\hat{y}^{(i)}$ e valori veri $y^{(i)}$:

$$
\text{MAE} = \frac{1}{m}\sum_{i=1}^{m}\bigl|\hat{y}^{(i)}-y^{(i)}\bigr|,
\qquad
\text{MSE} = \frac{1}{m}\sum_{i=1}^{m}\bigl(\hat{y}^{(i)}-y^{(i)}\bigr)^2,
\qquad
\text{RMSE} = \sqrt{\text{MSE}} .
$$

[L'MSE eleva al quadrato gli scarti, quindi pesa di più gli errori
grandi]{.pt-matita}, ed è più sensibile ai valori anomali (*outlier*). La
radice, cioè l'RMSE, riporta il valore nell'unità del target.

MSE e MAE hanno minimizzatori diversi. Fra tutte le costanti $c$, infatti,
$\sum_i(y_i-c)^2$ è minima nella media e $\sum_i|y_i-c|$ nella mediana;
analogamente, per un modello la perdita quadratica stima la media
condizionata $\mathbb{E}[y\mid\mathbf{x}]$ e quella assoluta la mediana
condizionata {cite}`hastie2009elements`. Di conseguenza, un solo valore
anomalo sposta la retta ai minimi quadrati e lascia quasi ferma quella ai
valori assoluti (`QuantileRegressor` con `quantile=0.5` e `alpha=0.0`
minimizza la somma dei valori assoluti):

```python
import numpy as np
from sklearn.linear_model import LinearRegression, QuantileRegressor

rng = np.random.default_rng(0)
x = np.linspace(0, 10, 50).reshape(-1, 1)
y = 2 * x.ravel() + 1 + rng.normal(0, 1, 50)   # pendenza 2, intercetta 1
y_anomalo = y.copy()
y_anomalo[-1] += 40                            # un solo valore anomalo, in fondo

print("                 minimi quadrati   valori assoluti")
for nome, dati in (("senza anomalo", y), ("con un anomalo", y_anomalo)):
    qua = LinearRegression().fit(x, dati)
    ass = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(x, dati)
    print(f"{nome:15s}  {qua.coef_[0]:.2f} x {qua.intercept_:+.2f}      "
          f"{ass.coef_[0]:.2f} x {ass.intercept_:+.2f}")
```

```text
                 minimi quadrati   valori assoluti
senza anomalo    2.12 x +0.55      2.13 x +0.44
con un anomalo   2.58 x -0.96      2.13 x +0.44
```

Il **coefficiente di determinazione** $R^2$ confronta l'errore del modello con
quello del predittore banale, che risponde sempre con la media di $y$:

$$
R^2 = 1 - \frac{\sum_i \bigl(y^{(i)}-\hat{y}^{(i)}\bigr)^2}
{\sum_i \bigl(y^{(i)}-\bar{y}\bigr)^2},
$$

dove $\bar{y}$ è la media dei valori osservati. Il valore $R^2=1$ corrisponde
alla previsione perfetta, il valore $R^2=0$ equivale a predire sempre
$\bar{y}$; sono possibili anche valori negativi, che segnalano un modello
peggiore della semplice media.

`````

## Quando il target ha un ordine ma non una distanza

Fra la categoria e il numero c'è un caso intermedio, frequente e quasi sempre
trattato male: il **target ordinale**. Ne sono esempi la fascia d'età, le
stelle di una recensione, la classe energetica e la gravità di una diagnosi:
sono categorie, ma disposte in fila.

`````{tab} Elementare

La risposta giusta è «30-40». Se il modello dice «40-50» ha sbagliato di poco;
se dice «over 70» ha scambiato una ragazza per sua nonna. Fra una fascia e
l'altra, però, non c'è una distanza definita: si sa soltanto quale fascia
viene prima e quale dopo.

[L'accuratezza non vede niente di tutto questo, e conta i due errori come
identici]{.pt-matita}. Per di più, chi sceglie il modello guardando
l'accuratezza può finire per preferire quello che sbaglia di più.

Mettiamo alla prova due modelli su cinque fasce d'età. Il primo sbaglia
sempre, ma sempre di una fascia sola: dice «40-50» quando la risposta giusta
è «30-40». Il secondo indovina una volta su cinque, e nelle altre quattro
risponde con la fascia più lontana possibile. Il primo ha accuratezza zero, il
secondo $0{,}20$, e chi sceglie in base all'accuratezza prende il secondo.
Eppure il primo finisce sempre nella fascia accanto, mentre il secondo
scambia i ventenni per gli ottantenni.

I rimedi sono due, a seconda della precisione che si vuole ottenere. Il più
semplice considera giusta anche la risposta nella fascia adiacente, e chi lo
usa deve dichiararlo, perché il confine a una fascia di distanza l'ha scelto
lui. Il più solido pesa ogni errore in base alla sua distanza dalla risposta
giusta (il nome da cercare è *kappa di Cohen pesato*): così lo scambio fra due
fasce vicine costa molto meno di quello fra la prima e l'ultima.

Questo voto, però, dipende anche da come le persone si distribuiscono fra le
fasce. Lo si vede portando lo stesso modello in due sale d'attesa diverse, con
tre fasce soltanto invece di cinque. Il modello sposta la risposta di una
fascia una volta su cinque, verso l'alto o verso il basso a caso, e quando
dovrebbe uscire dalla scala lascia la persona dov'è. Nella prima sala le tre
fasce sono ugualmente affollate, e il voto è $0{,}90$. Nella seconda novantotto
persone su cento stanno nella prima fascia, e il voto scende a $0{,}47$, anche
se gli errori sono gli stessi: a cambiare è stata soltanto la sala d'attesa.
Per questo il kappa serve a confrontare due modelli sulle stesse persone, e non
due sistemi che lavorano su popolazioni diverse.

C'è poi una strada che lascia stare la misura e cambia il problema. Se le
fasce stanno in fila, si può trattare il compito come una regressione: si
predice un numero, gli anni, e poi lo si divide in fasce. Il metodo funziona
bene quando le fasce sono equidistanti, e male quando non lo sono, come fra
«lieve» e «moderato», fra cui può esserci molta meno distanza che fra
«moderato» e «grave».

Il rimedio è non decidere a priori dove tagliare: il modello sceglie i punti
di taglio guardando i dati, e così può accorgersi che fra due fasce c'è
pochissimo spazio e fra altre due moltissimo.

`````

`````{tab} Superiore

Un target ordinale ha $K$ classi dotate di un ordine totale ma non di una
metrica: sappiamo che $c_1 \prec c_2 \prec c_3$, ma non che la distanza fra le
prime due sia uguale a quella fra la seconda e la terza. [Trattarlo come
nominale significa perdere l'ordine; trattarlo come numerico significa
imporgli una distanza che non ha]{.pt-matita}.

Per quanto riguarda le metriche, l'accuratezza è insensibile all'ordine. Una
correzione grossolana ma diffusa è l'accuratezza *one-off*, che considera
corretta anche la classe adiacente ($|\hat{y}-y| \leq 1$): è utile per
dichiarare quanto un sistema sia «quasi giusto», ma è arbitraria, perché la
soglia a uno non ha giustificazione. La misura di riferimento è il **kappa di
Cohen pesato quadraticamente**,

$$
\kappa_w = 1 - \frac{\sum_{ij} w_{ij}\, O_{ij}}{\sum_{ij} w_{ij}\, E_{ij}},
\qquad w_{ij} = \frac{(i-j)^2}{(K-1)^2},
$$

dove $\mathbf{O}$ è la matrice di confusione osservata ed $\mathbf{E}$ quella
attesa per caso, date le distribuzioni marginali. I pesi quadratici
penalizzano l'errore in proporzione al quadrato della distanza fra le classi,
e per questo diverse competizioni su diagnosi a stadi hanno adottato questa
misura.

La normalizzazione per $\mathbf{E}$, però, corregge l'accordo dovuto al caso
su quel particolare dataset, e per questo il valore dipende dalle marginali.
È il cosiddetto «paradosso del kappa» {cite}`feinstein1990high`: a parità di
meccanismo d'errore, il kappa cade bruscamente quando le classi si
sbilanciano.

Consideriamo un modello che sbaglia sempre allo stesso modo: nel $20\%$ dei
casi sposta la risposta di una classe, verso l'alto o verso il basso a sorte.
Fanno eccezione gli esempi che stanno a un estremo, che da una parte non hanno
dove andare e in quella metà dei casi restano dove sono. Calcolato in
valore atteso su tre popolazioni con tre classi, il kappa pesato passa da
$0{,}90$ con classi bilanciate a $0{,}80$ con proporzioni $90/5/5$, e a
$0{,}47$ con proporzioni $98/1/1$. L'accuratezza, negli stessi tre casi,
*sale* da $0{,}867$ a $0{,}895$ e a $0{,}899$, perché sbilanciare la
popolazione significa inserirvi sempre più esempi della classe estrema, che è
quella su cui il modello sbaglia meno.

Il kappa va quindi letto come una misura interna a un dataset, non come un
punteggio trasferibile da un dataset all'altro: due sistemi valutati su
popolazioni con prevalenze diverse non hanno kappa confrontabili.

Per quanto riguarda il modello, la soluzione elegante è la **regressione
ordinale**. Invece di $K$ probabilità indipendenti si stimano una variabile
latente continua e $K-1$ soglie, e la probabilità cumulata
$P(y \leq k) = \sigma(\tau_k - f(\mathbf{x}))$ è monotona per costruzione.
Qui $f(\mathbf{x})$ è la variabile latente stimata,
$\tau_1 < \dots < \tau_{K-1}$ sono le soglie apprese (da non confondere con la
soglia di decisione $\tau^\star$ dei costi) e $\sigma$ è la sigmoide.

Rispetto alla regressione seguita da un arrotondamento, il vantaggio pratico è
che le soglie vengono apprese invece di essere imposte equidistanti, e il
modello può quindi scoprire che fra due classi c'è poco spazio e fra altre due
molto.

`````

## Scegliere la metrica giusta

Una metrica migliore in assoluto non esiste: la scelta dipende dal problema, e
si fa rispondendo ad alcune domande. Il target è una categoria o un numero? Se
è una categoria, le classi sono bilanciate o sbilanciate? Nel primo caso
l'accuratezza può bastare, nel secondo servono precision, recall, F1 o AUC.
Dei due errori, quale costa di più: un falso allarme o un caso mancato? La
metrica definisce che cosa intendiamo per «successo» del modello, e per questo
la si sceglie prima di addestrarlo.

Scelta la metrica, resta da stabilire quanto ci si possa fidare del valore che
fornisce.

`````{tab} Elementare

Un'accuratezza del novanta per cento misurata su mille esempi equivale a un
sondaggio fatto su mille persone, e come ogni sondaggio ha il suo margine di
errore: un paio di punti in più o in meno, come spiega la {doc}`sezione su
probabilità e statistica </Matematica/probabilita-statistica>`. Per la recall,
però, gli intervistati sono soltanto i positivi. Se il caso cercato è raro,
uno su cento, su mille esempi i positivi sono una decina, e una recall di otto
su dieci è un sondaggio su dieci persone: il valore vero può trovarsi quasi
ovunque, fra la metà e quasi tutti i positivi.

[Il numero si scrive quindi con il suo margine, calcolato sui casi che
contano]{.pt-matita}. Due modelli provati sugli stessi esempi, poi, si
confrontano guardando gli esempi su cui si comportano in modo diverso, non
mettendo uno accanto all'altro i due margini.

`````

`````{tab} Superiore

Ogni metrica calcolata su un test set finito è una stima, e ha il suo margine.
L'accuratezza su $m_{\text{te}}$ esempi indipendenti ha errore standard
$\sqrt{p(1-p)/m_{\text{te}}}$, cioè circa un punto attorno al $90\%$ con mille
esempi (il margine al $95\%$ vale due punti). [Per la recall la dimensione del
campione è il numero dei positivi, non quello degli esempi]{.pt-matita}: con
prevalenza dell’$1\%$ e mille esempi i positivi sono una decina, e una recall
di $0{,}8$ ha errore standard $\sqrt{0{,}8\cdot 0{,}2/10}\approx 0{,}13$. Con
così pochi casi, però, l'approssimazione normale non regge, e l'intervallo di
Wilson di 8 su 10 va da $0{,}49$ a $0{,}94$.

Il valore si riporta quindi con il suo intervallo: di Wilson per le
proporzioni, per bootstrap per l'AUC e per le metriche composte come
l’$F_1$. Due modelli valutati sullo stesso test set si confrontano invece
sugli esempi in cui si comportano in modo diverso, con il test di McNemar
{cite}`mcnemar1947note`, e non sovrapponendo i due intervalli.

```python
import numpy as np
from scipy.stats import binomtest

def errore_standard(p, n):    # deviazione standard di una proporzione su n esempi
    return np.sqrt(p * (1 - p) / n)

print(f"accuratezza 0,90 su 1000 esempi: {errore_standard(0.90, 1000):.4f}")
print(f"recall 0,80 su 10 positivi:      {errore_standard(0.80, 10):.3f}")
wilson = binomtest(8, 10).proportion_ci(method="wilson")
print(f"intervallo di Wilson di 8 su 10: da {wilson.low:.2f} a {wilson.high:.2f}")
```

```text
accuratezza 0,90 su 1000 esempi: 0.0095
recall 0,80 su 10 positivi:      0.126
intervallo di Wilson di 8 su 10: da 0.49 a 0.94
```

`````

## Dopo il numero: guardare dove sbaglia

Una metrica riassume in un numero il comportamento del modello su migliaia di
esempi, e per farlo li tratta tutti allo stesso modo. Così facendo, però,
perde un'informazione: quanto il modello ha sbagliato su ciascun esempio, e
quindi l'ordine degli esempi dal peggiore al migliore. Recuperare questo
ordine richiede due righe di codice, e sposta l'obiettivo dal misurare al
capire che cosa fare.

`````{tab} Elementare

Chi corregge trenta compiti in classe non si ferma alla media della classe:
prende i tre compiti andati peggio e li rilegge, perché lì dentro trova
sempre una di due cose, e sono tutte e due utili. Può darsi che la domanda
fosse scritta male, o che la griglia di correzione desse per giusta la
risposta sbagliata: allora l'errore è del compito, non di chi lo ha svolto.
Oppure la domanda era giusta e difficile, e quello è l'argomento su cui
tornare la settimana dopo.

Con un modello si fa lo stesso. Per ogni esempio di prova c'è un numero che
dice quanto la risposta del modello è stata sbagliata, e basta ordinare gli
esempi dal peggiore. In cima si trovano le stesse due cose: esempi con
l'etichetta sbagliata (il modello ha ragione e il dato ha torto) ed esempi
davvero difficili, che indicano dove serve altro materiale. In più, quegli
esempi sono pochissimi, e trovarli a mano richiederebbe ore, mentre [la
graduatoria li concentra in cima]{.pt-matita}.

`````

`````{tab} Superiore

La quantità da ordinare è la **perdita per esempio**, cioè il termine che la
funzione di costo somma o media prima di restituire un numero solo. Per un
classificatore probabilistico è la log-loss del singolo campione,
$\ell_i = -\log \hat{p}_i(y_i)$, che misura la sorpresa del modello davanti
all'etichetta vera. La perdita cresce senza limite man mano che la
probabilità assegnata alla classe vera tende a zero, e per questo [pone in
cima alla graduatoria gli esempi su cui il modello ha sbagliato con
convinzione]{.pt-matita}.

L'ordinamento per $\ell_i$ decrescente porta alla luce due popolazioni, che si
riconoscono esaminando gli esempi:

- il **rumore d'etichetta** (*label noise*), quando $y_i$ è sbagliata: il
  modello ha imparato la regola giusta dal resto dei dati e la applica, e
  quindi si discosta dall'etichetta con alta confidenza. In questi casi la
  correzione va fatta sul dataset;
- la **difficoltà intrinseca**, quando $y_i$ è corretta ma l'esempio sta
  vicino al confine di decisione o in una regione poco rappresentata. In
  questi casi la correzione va fatta sul modello o sulla raccolta dei dati.

Anche la coda opposta della graduatoria ha un suo uso. Gli esempi con
$\ell_i$ minima sono quelli su cui il modello è più sicuro, e una $\ell_i$
quasi nulla su un esempio che *dovrebbe* essere difficile è il segno di un
*data leakage*, una fuga di informazione dal futuro: una caratteristica che
contiene il bersaglio.

La graduatoria è informativa solo se la perdita è calcolata su esempi che il
modello non ha usato per imparare, cioè sulla validazione o su previsioni
fuori campione (*out-of-fold*). Un modello che interpola, come un albero non
potato, ha infatti perdita zero su tutti gli esempi di addestramento,
etichette sbagliate comprese.

Il costo computazionale è quasi nullo, perché la perdita per esempio è già
stata calcolata per ottenere la metrica, e l'unica differenza è che non la si
somma. È la forma più semplice di un metodo più elaborato, il *confident
learning* {cite}`northcutt2021confident`, che confronta le probabilità fuori
campione con una soglia per ciascuna classe.

`````

### In pratica: le etichette sbagliate salgono in cima

Per mettere alla prova l'ordinamento si può prendere un dataset pulito,
rendere sbagliata di proposito una piccola frazione delle etichette, e contare
quante di queste etichette sbagliate finiscono nelle prime posizioni della
graduatoria. Poiché si sa quali etichette sono state alterate, la domanda ha
una risposta esatta.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss

X, y_vero = make_classification(n_samples=2000, n_features=12, n_informative=6,
                                flip_y=0, class_sep=1.2, random_state=0)
rng = np.random.default_rng(0)
y = y_vero.copy()
guasti = rng.choice(len(y), size=60, replace=False)   # 3% di etichette sbagliate
y[guasti] = 1 - y[guasti]
sbagliata = np.zeros(len(y), bool)
sbagliata[guasti] = True

Xtr, Xva, ytr, yva, gtr, gva = train_test_split(
    X, y, sbagliata, test_size=0.4, random_state=0)
mod = LogisticRegression(max_iter=1000).fit(Xtr, ytr)

print(f"accuratezza sulla validazione: {accuracy_score(yva, mod.predict(Xva)):.3f}")
print(f"etichette sbagliate nella validazione: {gva.sum()} su {len(gva)}"
      f" ({100 * gva.mean():.1f}%)")

# la perdita di OGNI esempio, invece della loro media: è tutto il gesto
p = mod.predict_proba(Xva)
perdita = np.array([log_loss([v], [pi], labels=[0, 1]) for v, pi in zip(yva, p)])
ordine = np.argsort(-perdita)

for k in (10, 25, 50):
    print(f"   fra i {k:3d} con la perdita più alta: {gva[ordine[:k]].sum():3d}"
          f" sbagliate  ({100 * gva[ordine[:k]].mean():5.1f}%)")
print(f"   in tutta la validazione ({len(gva)}):   {gva.sum():3d} sbagliate"
      f"  ({100 * gva.mean():5.1f}%)")
```

```text
accuratezza sulla validazione: 0.899
etichette sbagliate nella validazione: 22 su 800 (2.8%)
   fra i  10 con la perdita più alta:   8 sbagliate  ( 80.0%)
   fra i  25 con la perdita più alta:  14 sbagliate  ( 56.0%)
   fra i  50 con la perdita più alta:  20 sbagliate  ( 40.0%)
   in tutta la validazione (800):    22 sbagliate  (  2.8%)
```

Le etichette sbagliate sono il $2{,}8\%$ della validazione, e questa è la
probabilità di incontrarne una estraendo un esempio a caso. Fra i dieci esempi
con la perdita più alta, invece, sono l’$80\%$, cioè circa ventinove volte
più frequenti. Per decidere quanto tempo dedicare alla ricerca conta
soprattutto la riga dei cinquanta: [esaminandoli se ne ritrovano venti su
ventidue, cioè il $91\%$ delle etichette sbagliate, guardando cinquanta esempi
invece di ottocento]{.pt-matita}.

L'accuratezza, intanto, vale $0{,}899$ e non dice niente di tutto questo. Non
si tratta di un difetto della metrica: il suo compito è riassumere la prova in
un numero, e trovare le etichette sbagliate è un altro lavoro.

## In pratica, con scikit-learn

Con `scikit-learn` tutte queste metriche si calcolano in poche righe, a
partire dalle etichette vere e dalle predizioni.

```{code-block} python
:class: pt-non-eseguibile

from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_auc_score, mean_absolute_error, r2_score)

# --- classificazione ---
# Attenzione all'orientamento: scikit-learn mette la VERITÀ in riga e la
# PREDIZIONE in colonna, ed elenca le etichette in ordine crescente, quindi la
# classe 0 (negativa) per prima. Esce [[VN, FP], [FN, VP]]: la figura della
# matrice di confusione porta gli stessi quattro numeri, con VP e VN
# scambiati di posto.
print(confusion_matrix(y_test, y_pred))
# con labels=[1, 0] VP passa in alto a sinistra come nella figura, ma i due
# errori restano scambiati fra loro, perché la verità resta in riga
print(confusion_matrix(y_test, y_pred, labels=[1, 0]))

# precision, recall e F1 per classe; le righe "macro avg" e "weighted avg"
# sono le due medie, e su più classi la scelta fra loro cambia il verdetto
print(classification_report(y_test, y_pred))

# AUC: richiede le probabilità, non le classi secche
proba = modello.predict_proba(X_test)[:, 1]   # probabilità della classe positiva
print("AUC:", roc_auc_score(y_test, proba))

# --- regressione: altri dati e un altro modello, il target qui è continuo ---
print("MAE:", mean_absolute_error(y_test_reg, y_pred_reg))
print("R2 :", r2_score(y_test_reg, y_pred_reg))
```

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Tutto comincia contando i quattro esiti del rilevatore di fumo: allarme
  giusto, falso allarme, incendio mancato, silenzio giusto. Da questi quattro
  numeri si ricava ogni altra misura.
- La percentuale di risposte giuste (l'accuratezza) inganna quando una
  risposta è molto più frequente dell'altra: il modello che dice sempre «sano»
  prende 99 su 100 e non ha mai trovato un malato. Con un caso raro i rimedi
  sono quattro, dal più semplice: cambiare il voto (recall, F1, curva
  precision-recall), spostare la soglia, pesare di più la classe rara,
  intervenire sui dati (solo dopo aver messo da parte quelli del voto).
- Precision e recall rispondono a due domande diverse: *quando dice sì, quanto
  spesso ha ragione?* (la precision) e *di tutti i casi veri, quanti ne
  trova?* (la recall). Alzare l'una abbassa l'altra; la F1 è un voto unico,
  alto solo se lo sono entrambe. Nello screening medico conta di più trovare
  tutti i malati, nell'antispam conta di più non cestinare un'email buona.
- Spostando la soglia si cambia il compromesso senza riaddestrare il modello;
  la curva ROC mostra tutti i compromessi insieme, e l'area sotto di essa
  (l'AUC) è un voto fra $0$ e $1$: $1$ è perfetto, $0{,}5$ è il voto di chi
  risponde a caso, e sotto quel valore il modello sta scambiando le due
  classi.
- Un «novantaquattro per cento» non si giudica su un caso solo, ma sul gruppo:
  si mettono i casi in dieci cassetti secondo la probabilità dichiarata dal
  modello e si conta, cassetto per cassetto, quanti erano davvero positivi. È
  la calibrazione, e si corregge senza riaddestrare, con una tavola di
  conversione imparata su casi mai visti, che non cambia l'ordine e quindi
  lascia la graduatoria com'era (la scaletta a gradini può però creare dei
  pari merito). Chi risponde sempre lo stesso numero è calibrato ma inutile:
  onestà e capacità di distinguere sono due qualità separate.
- Se la risposta è un numero, MAE e RMSE dicono di quanto sbagliamo, nella
  stessa unità del target (euro, gradi), e l'RMSE è più severo con gli errori
  grandi; per questi due si cerca il valore più basso. L'R² dice invece quanto
  siamo migliori di chi risponde sempre con la media, e per l'R² si cerca il
  valore più alto.
- Per una risposta ordinata, come le fasce d'età, l'accuratezza può premiare
  il modello che sbaglia di più: bisogna pesare ogni errore in base alla sua
  distanza dalla risposta giusta.
- Ogni metrica è come un sondaggio, e ha un margine che dipende dal numero dei
  casi che contano: per la recall, i soli positivi.
- Ordinare gli esempi dal peggiore aiuta a trovare le etichette sbagliate,
  purché la perdita sia calcolata su esempi che il modello non ha usato per
  imparare.
- La metrica si sceglie prima di addestrare il modello, guardando quale dei
  due errori costa di più.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La matrice di confusione conta i quattro esiti (VP, FP, FN, VN), da cui
  deriva ogni metrica di classificazione. L'orientamento non è universale:
  `scikit-learn` mette la verità in riga, la predizione in colonna e la
  classe $0$ per prima.
- L'accuratezza inganna con classi sbilanciate: premia chi predice sempre la
  classe maggioritaria.
- La precision penalizza i falsi allarmi, la recall i casi mancati, e la
  $F_1$ le riassume in un solo numero. Nello screening medico si privilegia
  la recall, nell'antispam la precision. Con $K$ classi va dichiarata la
  media: la *micro* coincide con l'accuratezza, la *macro* dà peso alle classi
  rare.
- L'AUC misura la qualità del classificatore indipendentemente dalla soglia,
  in $[0,1]$, con $0{,}5$ come punteggio del caso e non come minimo. Vale
  $P(s^+>s^-) + \tfrac12 P(s^+=s^-)$, e il mezzo punto sui pareggi non è
  opzionale.
- Con costi noti la soglia ottimale è
  $c_{\text{FP}}/(c_{\text{FP}} + c_{\text{FN}})$, se le decisioni corrette
  non costano né rendono nulla e se $\hat p$ è calibrata; altrimenti contano
  le differenze fra costi e guadagni.
- La calibrazione, $P(y=1\mid\hat{p}=q)=q$, si stima per intervalli con il
  diagramma di affidabilità e si riassume con l'ECE (più basso è meglio), che
  dipende dalla partizione e va dichiarato insieme a essa. Si corregge a
  posteriori, su dati indipendenti (Platt, temperatura, isotonica); una
  trasformazione crescente in senso stretto lascia l'AUC invariata, mentre
  l'isotonica può creare pari merito e spostarla di poco. Da sola la
  calibrazione non ordina i modelli, perché il predittore costante è calibrato
  e ha AUC $0{,}5$: il criterio è massimizzare la finezza (quanta poca
  incertezza le previsioni dichiarano) sotto il vincolo della calibrazione.
- Per la regressione, MAE e RMSE si esprimono nell'unità del target (l'RMSE
  punisce di più i grandi errori) e si minimizzano; l’$R^2$, frazione di
  varianza spiegata, si massimizza, ed è negativo se il modello fa peggio
  della media.
- Per un target ordinale si usa il kappa di Cohen pesato quadraticamente (più
  alto è meglio), che però dipende dalle marginali e non si confronta fra
  popolazioni diverse.
- Ogni metrica su un test finito è una stima e si riporta con il suo
  intervallo (Wilson, bootstrap); per la recall il campione è formato dai soli
  positivi. Due modelli sullo stesso test si confrontano con il test di
  McNemar sui disaccordi.
- La graduatoria delle perdite per esempio trova il rumore d'etichetta solo se
  la perdita è fuori campione (forma semplice del *confident learning*).
- La metrica va scelta *prima*, in base al problema e al costo degli errori.
```

`````
