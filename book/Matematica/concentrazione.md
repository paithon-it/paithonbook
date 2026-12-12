---
titolo_ricerca: "Disuguaglianze di concentrazione: quanto sbaglia una media"
descrizione: "Quanto può allontanarsi una media dal suo valore atteso: le
  disuguaglianze di Markov, Čebyšëv e Hoeffding, e il prezzo di guardare i dati
  molte volte."
---
# Quanto può sbagliare una media: le disuguaglianze di concentrazione

Una quantità casuale assume soltanto di rado valori lontani dalla propria
media, e lo si può affermare senza sapere come è distribuita: senza supporre
che abbia una forma particolare, come quella di una campana, e senza ipotesi
sul meccanismo che la genera. Per dirlo bastano due numeri, il centro e la
larghezza, cioè la media e la deviazione standard.

Irénée-Jules Bienaymé pubblica nel 1853 la disuguaglianza che lo afferma, cioè
un enunciato della forma «la probabilità di questo evento non supera quel
numero». Quattordici anni dopo Pafnutij Čebyšëv la
ritrova in modo indipendente e la usa per dimostrare, in tre righe, la legge
dei grandi numeri. Da allora in Francia la si chiama disuguaglianza di
Bienaymé-Čebyšëv, mentre altrove porta il solo nome di Čebyšëv.

Chi lavora con i dati ha bisogno ogni giorno di risultati di questo tipo,
perché deve rispondere a domande come queste: quante prove servono per fidarsi
di una percentuale? Di quanto può sbagliare una media? Le risposte vengono
dalle **disuguaglianze di concentrazione** (*concentration inequalities*),
così chiamate perché dicono quanto una media resta concentrata intorno al
proprio valore atteso. I limiti che forniscono sono garantiti per ogni numero
di prove $n$, mentre quelli ricavati dal teorema del limite centrale sono
soltanto approssimazioni.

La curva a campana della {doc}`sezione su probabilità e
statistica </Matematica/probabilita-statistica>` descrive molte situazioni, ma
non tutte, e le disuguaglianze di concentrazione non hanno bisogno di supporla.
Ciascuna, però, richiede qualche informazione sui dati (la media, la varianza
o un intervallo che contiene i valori), e la dichiara fra le sue ipotesi.

## Con la sola media: la disuguaglianza di Markov

`````{tab} Elementare

In una sala piena di persone il reddito medio è di trentamila euro. Senza
sapere altro, quante di loro possono guadagnarne trecentomila?

Al massimo una su dieci, e per capirlo basta un ragionamento breve. Se fossero
anche solo undici su cento, i redditi di quelle undici persone, divisi fra
tutti i presenti, darebbero da soli più di trentamila euro a testa, e la media
della sala sarebbe più alta di quella che conosciamo.

In generale, la frazione di casi che arrivano alla soglia o la superano è al
più la media divisa per la soglia. Nella sala, trentamila diviso trecentomila
fa un decimo.

Della regola bisogna sapere due cose.

*La quantità non deve poter essere negativa.* Il ragionamento sulla sala
funziona perché nessuno guadagna meno di zero: chi sta sotto la soglia non può
abbassare il totale a piacere e compensare così i redditi di chi sta sopra.
Per una quantità che può assumere valori negativi la regola sarebbe falsa.

*La stima è generosa, e a volte è esatta.* Si può infatti costruire una sala in
cui la disuguaglianza diventa un'uguaglianza: dieci persone, di cui una
guadagna trecentomila euro e le altre nove non guadagnano niente. La media è
trentamila euro, e alla soglia arriva esattamente una persona su dieci.

Ne segue che [la regola non si può migliorare senza sapere qualcosa in
più]{.pt-matita}. Questa è anche la sua debolezza: nei casi reali quel «uno su
dieci» è di solito molto più alto della frazione vera.

`````

`````{tab} Superiore

Sia $X\ge 0$ una variabile aleatoria con media finita e $a>0$. La
**disuguaglianza di Markov** afferma

$$
\Pr[X \ge a] \;\le\; \frac{\mathbb{E}[X]}{a} .
$$

La dimostrazione occupa una sola riga. Poiché $X\ge 0$,

$$
\mathbb{E}[X] \;\ge\; \mathbb{E}\big[X\,\mathbf{1}\{X\ge a\}\big]
\;\ge\; a\,\Pr[X\ge a],
$$

dove $\mathbf{1}\{\cdot\}$ è la funzione indicatrice, che vale $1$ quando la
condizione è vera e $0$ altrimenti. Il primo passaggio trascura il contributo
dei valori inferiori alla soglia: poiché questo contributo non è negativo,
trascurarlo può soltanto ridurre il valore atteso. Il secondo passaggio
sostituisce ogni valore non inferiore alla soglia con la soglia stessa, che
non lo supera.

L'ipotesi $X\ge 0$ è essenziale: senza di essa, valori negativi possono
compensare i valori grandi, e la media non fornisce più alcuna informazione
sulla coda della distribuzione.

La disuguaglianza è inoltre ottimale, perché esiste una distribuzione per cui
vale con l'uguaglianza: $X=a$ con probabilità $\mathbb{E}[X]/a$ e $X=0$
altrimenti. [Non si può quindi migliorare a parità di
informazione]{.pt-matita}, e ogni disuguaglianza più forte richiede di
conoscere qualcosa in più sulla variabile.

`````

## Con media e larghezza: la disuguaglianza di Čebyšëv

La disuguaglianza di Markov usa soltanto la media. Se però la si applica al
quadrato dello scarto dalla media, $(X-\mu)^2$, che non è mai negativo e ha
per media la varianza, si ottiene un limite che sfrutta anche la varianza. Lo
stesso procedimento (applicare la disuguaglianza di Markov a una funzione non
negativa e crescente, qui il quadrato della distanza dalla media) si ritrova
nella dimostrazione della disuguaglianza di Hoeffding, dove la funzione è
l'esponenziale dello scarto.

`````{tab} Elementare

Lo scarto dalla media può essere positivo o negativo, quindi la regola della
sala non gli si applica. Elevato al quadrato, però, lo scarto non è mai
negativo, e in più il quadrato fa pesare i valori lontani molto più dei
vicini, come serve per contare i casi lontani dalla media. Il valore medio
dello scarto al quadrato, infine, è una grandezza già nota: la varianza, che
è il quadrato della larghezza.

A questo punto basta applicare allo scarto al quadrato la regola della sala.
Un valore lontano almeno due larghezze dalla media ha uno scarto al quadrato
pari ad almeno quattro volte la varianza, perché due al quadrato fa quattro.
La frazione di casi che arrivano a questa soglia, quindi, non supera la media
dello scarto al quadrato (la varianza) divisa per quattro volte la varianza:
un quarto. Con tre larghezze la soglia diventa nove volte la
varianza, e la frazione è al più un nono.

Togliendo dal totale la frazione dei casi lontani si ottiene una regola facile
da ricordare: almeno tre quarti dei dati stanno entro due larghezze dalla
media, e almeno otto su nove entro tre. Il ragionamento non ha richiesto nulla
sulla forma dei dati: né la campana, né la simmetria, né che i valori molto
lontani siano rarissimi. Per questo la regola vale per i redditi, per i tempi
di risposta di un server e per gli errori di un modello.

Il fatto di non richiedere nulla sulla forma ha però un limite, che si vede
confrontando la regola con il caso in cui la forma è nota. Se i dati seguono la
curva a campana, entro due larghezze dalla media non cade il settantacinque
per cento dei casi ma il novantacinque e mezzo (il «novantacinque» che si cita
di solito è questo numero, arrotondato), ed entro tre larghezze il novantanove
e sette. [La differenza fra quei numeri mostra quanto vale sapere la forma
della distribuzione]{.pt-matita}. Chi non la conosce deve accontentarsi della
garanzia più debole, che sui dati reali è quasi sempre molto più prudente del
necessario.

D'altra parte, esiste una situazione in cui la garanzia debole è esatta: dati
in cui un ottavo dei valori vale meno due, un ottavo vale più due e i restanti
tre quarti valgono zero.

In questo caso la media è zero, e la varianza è un ottavo per quattro più un
ottavo per quattro (quattro è il quadrato di due), che fa uno; quindi anche la
larghezza è uno. A due larghezze o più dalla media stanno i valori meno due e
più due, esattamente un quarto dei dati. La regola diventa un'uguaglianza:
senza conoscere la forma, quindi, non si può sperare in un numero migliore.

`````

`````{tab} Superiore

Sia $X$ una variabile aleatoria con media $\mu$ e varianza $\sigma^2$ finite.
Applicando la disuguaglianza di Markov alla variabile non negativa
$(X-\mu)^2$, con soglia $k^2\sigma^2$, si ottiene

$$
\Pr\big[\,|X-\mu| \ge k\sigma\,\big]
= \Pr\big[(X-\mu)^2 \ge k^2\sigma^2\big]
\le \frac{\mathbb{E}[(X-\mu)^2]}{k^2\sigma^2}
= \frac{1}{k^2} ,
$$

che è la **disuguaglianza di Čebyšëv**. Con una soglia assoluta al posto di un
multiplo della deviazione standard, la stessa disuguaglianza si scrive
$\Pr[|X-\mu|\ge\varepsilon] \le \sigma^2/\varepsilon^2$.

Per $k=2$, ad esempio, la disuguaglianza dà $\Pr \le 1/4$ e per $k=3$ dà
$\Pr\le 1/9$, mentre le code esatte di una gaussiana valgono $0{,}0455$ e
$0{,}0027$: il limite vale cinque volte e mezzo il valore esatto nel primo
caso, e quarantuno volte nel secondo. [Questi fattori misurano il vantaggio,
sulle code, di sapere che la distribuzione è gaussiana]{.pt-matita}.

Anche questa disuguaglianza è ottimale. Per ogni $k\ge1$ esiste infatti una
distribuzione a tre punti per cui vale con l'uguaglianza: $X=\pm\sigma k$,
ciascuno con probabilità $1/(2k^2)$, e $X=0$ con la probabilità restante.
Questa distribuzione ha media zero, varianza $\sigma^2$ e coda esattamente
uguale a $1/k^2$.

Dalla disuguaglianza di Čebyšëv la **legge dei grandi numeri** segue in tre
righe. Siano $X_1,\dots,X_n$ indipendenti e identicamente distribuite con
varianza $\sigma^2$: la media campionaria $\bar{X}_n$ ha varianza
$\sigma^2/n$, e quindi

$$
\Pr\big[\,|\bar{X}_n - \mu| \ge \varepsilon\,\big]
\;\le\; \frac{\sigma^2}{n\,\varepsilon^2}
\;\xrightarrow[n\to\infty]{}\; 0 .
$$

La {doc}`sezione su probabilità e statistica <probabilita-statistica>`
enunciava questo risultato e ne indicava la velocità. La disuguaglianza di
Čebyšëv lo dimostra nella forma debole, sotto un'ipotesi in più: che la
varianza esista. In compenso la dimostrazione non richiede nemmeno
l'indipendenza piena, perché per scrivere $\mathrm{Var}(\bar{X}_n)=\sigma^2/n$
basta che le $X_i$ siano scorrelate a due a due.

La legge debole vale anche quando è finita soltanto la media (teorema di
Khinčin), ma la si dimostra con altri strumenti, e senza la varianza si perde
la velocità di convergenza. Osserviamo infine da dove viene la scala
$1/\sqrt{n}$ dell'errore: nella disuguaglianza $\varepsilon$ compare al
quadrato accanto a $n$, quindi, a parità di probabilità, l'errore tollerato
decresce come l'inverso della radice del numero di prove.

`````

## Quando i valori stanno in un intervallo: Hoeffding

Il limite di Čebyšëv alla probabilità di un errore grande diminuisce come
$1/n$, dove $n$ è il numero di prove, e $1/n$ diminuisce lentamente. [Se in
più i valori stanno in un intervallo noto, il limite diminuisce invece
esponenzialmente in $n$]{.pt-matita}, e il vantaggio cresce con la sicurezza
richiesta. Per una variabile in $[0,1]$, ad esempio, a parità di tolleranza
(lo scarto ammesso fra la media misurata e quella vera) e con una probabilità
di errore di uno su venti, le prove necessarie si riducono di un fattore 2,7
rispetto a Čebyšëv (con $\sigma^2\le 1/4$); con uno su mille il fattore è
circa 66.

`````{tab} Elementare

Le risposte di un modello a un quiz sono giuste o sbagliate, e valgono uno
oppure zero: non ci sono valori intermedi e, soprattutto, nessuna risposta può
valere mille. Questa informazione in più (i valori stanno dentro un intervallo
noto) rende le garanzie più forti, perché esclude lo scenario
peggiore, quello in cui un solo caso enorme sposta da solo la media.

Con i valori limitati, il massimo che la garanzia ammette per la probabilità
di sbagliare di molto non diminuisce soltanto in proporzione inversa al numero
di prove, ma molto più in fretta: ogni prova in più lo moltiplica per una
frazione fissa, minore di uno.

Questa garanzia risolve un problema pratico, quello che si affronta prima di
preparare un banco di prova: quante domande servono perché l'accuratezza
misurata disti meno di due punti percentuali da quella vera (la
**tolleranza**), con il rischio di mancare questo obiettivo al più una volta su
venti? È lo stesso rischio che i sondaggi danno per accettabile. Le risposte
possibili sono tre:

- se non si sa niente della forma e si usa soltanto la larghezza, servono
  12 500 domande;
- se si sa che le risposte stanno fra zero e uno, ne bastano 4 612;
- se si assume la curva a campana, che qui è un'approssimazione ragionevole ma
  resta un'approssimazione, ne bastano 2 401. È il calcolo dei sondaggi: il
  margine di errore in punti è circa cento diviso la radice delle interviste, e
  qui la radice è 49, che dà circa due punti.

La differenza fra le tre risposte sta tutta nelle ipotesi che si è disposti a
fare. Nella maggior parte dei casi la
risposta onesta è la seconda: non chiede niente che non si possa controllare,
e le domande che servono sono meno della metà di quelle della prima.

Nessuna delle tre risposte dipende da quanto è grande l'insieme da cui si
estraggono le domande. Per misurare l'accuratezza di un modello su un miliardo
di casi possibili servono le stesse quattromilaseicento domande che
servirebbero se i casi fossero centomila, purché le domande siano scelte a
caso. È come assaggiare una minestra: un cucchiaio basta a sapere quanto è
salata, che la pentola sia piccola o grande, purché la minestra sia ben
mescolata.

`````

`````{tab} Superiore

Siano $X_1,\dots,X_n$ variabili aleatorie indipendenti, con $X_i\in[a,b]$ e
media comune $\mu$. La **disuguaglianza di Hoeffding**
{cite}`hoeffding1963probability` afferma che

$$
\Pr\big[\,|\bar{X}_n - \mu| \ge \varepsilon\,\big]
\;\le\; 2\exp\!\left(-\frac{2n\varepsilon^2}{(b-a)^2}\right) .
$$

Il confronto con Čebyšëv è netto: $1/(n\varepsilon^2)$ contro
$e^{-2n\varepsilon^2}$, cioè un decadimento polinomiale contro uno
esponenziale. In cambio serve l'ipotesi di limitatezza, che l'accuratezza
soddisfa sempre, perché è la media di valori pari a zero o a uno. Lo stesso
vale per la precision e la recall, che però sono medie calcolate su una parte
degli esempi: la precision sui soli esempi predetti positivi, la recall sui
soli esempi realmente positivi. L’$n$ da usare nella formula è quindi il
numero di questi esempi, spesso molto più piccolo del totale.

La dimostrazione ripete il procedimento usato per Čebyšëv, con una funzione
più ripida del quadrato. Per ogni $s>0$ la funzione $x\mapsto e^{sx}$ è
positiva e crescente, quindi la disuguaglianza di Markov dà

$$
\Pr\big[\bar{X}_n-\mu\ge\varepsilon\big]
\le e^{-sn\varepsilon}\,\mathbb{E}\Big[e^{s\sum_i (X_i-\mu)}\Big]
=e^{-sn\varepsilon}\prod_{i=1}^n\mathbb{E}\big[e^{s(X_i-\mu)}\big],
$$

dove l'uguaglianza con il prodotto discende dall'indipendenza. È l'unico punto
della dimostrazione in cui l'indipendenza serve, ed è qui che la garanzia cade
se i campioni sono correlati.

Il lemma di Hoeffding maggiora poi ciascun fattore con $e^{s^2(b-a)^2/8}$, e
vale per ogni variabile a valori in $[a,b]$. Per dimostrarlo poniamo
$\varphi(s)=\log\mathbb{E}\big[e^{s(X_i-\mu)}\big]$: si ha
$\varphi(0)=\varphi'(0)=0$, e $\varphi''(s)$ è la varianza di $X_i$ rispetto
alla distribuzione che si ottiene pesando ogni valore con $e^{sx}$. Anche
questa distribuzione assume valori in $[a,b]$, quindi la sua varianza è al più
$(b-a)^2/4$; lo sviluppo di Taylor con il resto di Lagrange dà allora
$\varphi(s)\le s^2(b-a)^2/8$.

Si ottiene così il limite $\exp\!\big(-sn\varepsilon+ns^2(b-a)^2/8\big)$, che
è minimo nel punto $s=4\varepsilon/(b-a)^2$, dove vale
$\exp\!\big(-2n\varepsilon^2/(b-a)^2\big)$. Il fattore $2$ davanti
all'esponenziale viene dall'altra coda, che si tratta allo stesso modo. Questo
procedimento, che applica Markov a $e^{sX}$ e poi sceglie il migliore
$s$, prende il nome di **metodo di Chernoff**, ed è lo schema comune a tutta
questa famiglia di disuguaglianze.

La disuguaglianza di Hoeffding usa soltanto l'ampiezza dell'intervallo in cui
la variabile assume valori, e ne ignora la varianza. Quando la varianza è molto
più piccola di $(b-a)^2/4$, come per un'accuratezza vicina al $99\%$, conviene
la **disuguaglianza di Bernstein**, che ne tiene conto: se $|X_i-\mu|\le M$ e
$\mathrm{Var}(X_i)\le\sigma^2$, allora

$$
\Pr\big[\,|\bar{X}_n-\mu|\ge\varepsilon\,\big]\;\le\;2\exp\!\left(-\frac{n\,\varepsilon^2}{2\sigma^2+\tfrac23 M\varepsilon}\right).
$$

Per un'accuratezza vera del $99\%$ ($\sigma^2\le 0{,}01$, $M\le1$), con
$\varepsilon=0{,}01$ e una probabilità di sbagliare $\delta=0{,}05$, bastano
$984$ esempi, contro i $18\,445$ richiesti da Hoeffding. In pratica la
varianza vera non è nota, e al suo posto si usa un maggiorante.

Risolvendo rispetto a $n$ la disuguaglianza di Hoeffding si ottiene la formula
che serve in pratica per decidere quanti esempi includere in un insieme di
prova:

$$
n \;\ge\; \frac{(b-a)^2\,\log(2/\delta)}{2\varepsilon^2} ,
$$

dove $\varepsilon$ è la **tolleranza** e $\delta$ la probabilità di sbagliare.
Ad esempio, per $[a,b]=[0,1]$, $\varepsilon = 0{,}02$ e $\delta = 0{,}05$ si
ottiene $n\ge 4612$. Con gli stessi valori, e con $\sigma^2\le 1/4$ (il
massimo per una variabile in $[0,1]$), la disuguaglianza di Čebyšëv richiede
$n\ge 12\,500$, mentre l'approssimazione normale dà
$n\ge (1{,}96)^2\cdot 0{,}25/\varepsilon^2 = 2401$.

Per l'accuratezza, che è la media di una variabile di Bernoulli, esiste anche
l'intervallo esatto di Clopper-Pearson. Nel caso peggiore ($p=1/2$) questo
intervallo richiede circa la metà degli esempi di Hoeffding; al suo confronto,
l'approssimazione normale, con i suoi $2401$ esempi, è già leggermente
ottimista. La disuguaglianza di Hoeffding ne richiede di più perché usa
soltanto il fatto che la variabile sta in $[0,1]$, e ignora che è di
Bernoulli. Per questo è lo strumento adatto a variabili limitate qualsiasi
(punteggi, perdite limitate), e meno adatto a contare risposte giuste.

Due osservazioni cambiano il modo in cui si progetta una valutazione. La prima
è che $n$ non dipende dalla cardinalità della popolazione, ma soltanto da
$\varepsilon$ e $\delta$. Il limite vale anche per il campionamento senza
reinserimento da una popolazione finita, in cui le estrazioni non sono
indipendenti (Hoeffding 1963, teorema 4); e se la popolazione ha meno di $n$
elementi il calcolo non serve, perché la si può misurare per intero.

La seconda è che $\varepsilon$ compare al quadrato, quindi dimezzare la
tolleranza quadruplica il numero di esempi necessari. È lo stesso andamento
$1/\sqrt{n}$ della legge dei grandi numeri, qui in forma esplicita.

`````

```python
import numpy as np

def hoeffding(eps, delta, ampiezza=1.0):
    """Quante prove servono per stare entro eps con probabilita' 1 - delta."""
    return np.ceil(ampiezza**2 * np.log(2 / delta) / (2 * eps**2))

def chebyshev(eps, delta, var_max=0.25):
    return np.ceil(var_max / (delta * eps**2))

print(chebyshev(0.02, 0.05), hoeffding(0.02, 0.05))   # -> 12500.0 4612.0
print(np.ceil(1.96**2 * 0.25 / 0.02**2))              # normale -> 2401.0

# quanto costa non sapere la forma: la garanzia di Cebysev contro la coda
# vera di una campana
from math import erf, sqrt
for k in (2, 3):
    coda = 1 - erf(k / sqrt(2))
    print(k, round(1 / k**2, 4), round(coda, 4), round(1 / k**2 / coda, 1))
# -> 2 0.25 0.0455 5.5
# -> 3 0.1111 0.0027 41.2

# dimezzare la tolleranza quadruplica il costo
print(hoeffding(0.01, 0.05), hoeffding(0.02, 0.05))   # -> 18445.0 4612.0

# con un'accuratezza vicina al 99% la varianza è al più 0,01, e Bernstein
# la mette in conto
def bernstein(eps, delta, var_max, M=1.0):
    return np.ceil((2 * var_max + 2 * M * eps / 3) * np.log(2 / delta) / eps**2)

print(bernstein(0.01, 0.05, var_max=0.01), hoeffding(0.01, 0.05))
# -> 984.0 18445.0
```

## Il prezzo di guardare molte volte

Le garanzie di Markov, di Čebyšëv e di Hoeffding valgono per una misura sola,
decisa prima di guardare i dati. Se invece si confrontano molte varianti di un
modello sullo stesso insieme di prova e si tiene la migliore, la misura della
vincitrice è distorta verso l'alto, e la garanzia valida per una singola
misura non si applica più. Questa distorsione è la cosiddetta **maledizione
del vincitore** (*winner's curse*).

`````{tab} Elementare

Ci sono cento varianti di un modello, identiche nella sostanza: tutte hanno la
stessa accuratezza vera, l'ottanta per cento. Si misurano tutte sullo stesso
insieme di prova, di mille esempi, e si tiene quella con il punteggio più alto.

Su mille domande un modello con l'ottanta per cento di accuratezza non ne
indovina esattamente ottocento, come cento lanci di una moneta non danno
sempre cinquanta teste. Ogni variante sbaglia domande in parte diverse, e il
suo punteggio cade un po’ sopra o un po’ sotto il valore vero.

La migliore, quindi, risulterà sopra l'ottanta per cento, e non di poco. Se si
ripete al computer l'intero esperimento duecento volte, la vincitrice ottiene
di solito un punteggio intorno all’$83$, e in un singolo esperimento può
arrivare all’$84{,}2$, oltre quattro punti sopra il valore vero.

Eppure nessuna delle cento è migliore delle altre: [la più alta è soltanto la
più fortunata, e il suo vantaggio apparente è tutto dovuto al
caso]{.pt-matita}. È la stessa situazione della scatola
delle mille monete della {doc}`sezione su probabilità e statistica
</Matematica/probabilita-statistica>`, dove una trentina di monete oneste
vengono accusate per puro caso.

Il meccanismo si capisce contando le occasioni. Ciascuna variante, da sola, ha
una probabilità piccola di sembrare molto migliore di quello che è; con cento
varianti, però, le occasioni sono cento, e la probabilità che almeno una sembri
molto migliore diventa grande. Questa probabilità può arrivare fino alla somma
delle cento probabilità piccole, ma non superarla.

I rimedi sono due, entrambi noti e poco usati. Il primo è tenere da parte un
secondo insieme di prova, mai guardato durante la selezione, su cui misurare
soltanto la vincitrice: quella misura torna affidabile perché è una misura
sola.

Il secondo rimedio è alzare l'asticella: più varianti si confrontano, più
grande deve essere un vantaggio per essere credibile. Di quanto alzarla lo
stabilisce un calcolo, e l'aumento è più piccolo di quanto ci si aspetterebbe:
passando da dieci varianti a mille, l'asticella si alza di meno del doppio.

`````

`````{tab} Superiore

La maledizione del vincitore si controlla con la disuguaglianza dell'unione
(*union bound*), detta anche di Boole, la stessa su cui nella
{doc}`sezione su probabilità e statistica <probabilita-statistica>` si fonda la
correzione di Bonferroni. Per eventi qualsiasi, comunque dipendenti fra loro,
vale

$$
\Pr\left[\bigcup_{i=1}^{k} A_i\right] \le \sum_{i=1}^{k}\Pr[A_i] .
$$

In particolare, consideriamo $k$ modelli valutati sullo stesso insieme, e sia
$A_i$ l'evento «la stima $i$-esima si discosta dal vero di almeno
$\varepsilon$». Perché la garanzia valga per tutti i modelli insieme, la
disuguaglianza di Hoeffding va richiesta a livello $\delta/k$ per ciascuno, e
la tolleranza diventa

$$
\varepsilon(k) = \sqrt{\frac{\log(2k/\delta)}{2n}} ,
$$

che cresce come $\sqrt{\log k}$. La crescita è lenta, ma non nulla: con
$n=1000$ e $\delta = 0{,}05$, passare da dieci a mille varianti allarga la
tolleranza di un terzo scarso.

Sullo stesso calcolo poggiano i limiti di generalizzazione della teoria
dell'apprendimento, dove $k$ è la cardinalità della classe di ipotesi: la
garanzia peggiora come la radice del logaritmo del numero di funzioni fra cui
si sceglie. È questa la ragione formale per cui una classe troppo ricca smette
di offrire garanzie.

Quando la classe è infinita, il conteggio si sostituisce con una misura di
complessità, la {doc}`dimensione VC </TeoriaApprendimento/dimensione-vc>` o la
{doc}`complessità di Rademacher </TeoriaApprendimento/rademacher-margine>`. Il
capitolo sulla {doc}`teoria dell'apprendimento </TeoriaApprendimento/overview>`
sviluppa a fondo questo caso, mentre la {doc}`sezione su overfitting e
validazione </MachineLearning/overfitting-validazione>` lo affronta dal lato
pratico.

[La correzione va applicata al numero di confronti effettivamente fatti, non a
quelli dichiarati]{.pt-matita}. Chi prova venti configurazioni, ne riporta una
e chiama le altre esplorazione preliminare ha comunque fatto venti confronti.

Il rimedio alternativo è un secondo insieme di prova, mai guardato durante la
selezione. Rispetto a questo insieme la vincitrice è un modello fissato e
indipendente dai suoi dati, e vale quindi la garanzia per una singola misura,
con $k=1$ e $\varepsilon=\sqrt{\log(2/\delta)/(2n)}$, senza il termine
$\log k$.

`````

```python
rng = np.random.default_rng(0)

# cento varianti tutte uguali nella sostanza, stesso insieme di prova
vera, n_prova, k = 0.80, 1000, 100
stime = rng.binomial(n_prova, vera, size=k) / n_prova

print(round(stime.mean(), 4), stime.max())      # -> 0.8009 0.842
print(round(np.sqrt(vera * (1 - vera) / n_prova), 5))   # scarto tipico -> 0.01265

# ripetendo l'esperimento, la vincitrice è quasi sempre gonfiata
massimi = [(rng.binomial(n_prova, vera, size=k) / n_prova).max()
           for _ in range(200)]
print(round(float(np.median(massimi)), 4))      # -> 0.83

# di quanto va allargata la tolleranza, in funzione di quante varianti si
# sono provate: cresce come la radice del logaritmo, cioè pianissimo
def tolleranza(k, n=1000, delta=0.05):
    return np.sqrt(np.log(2 * k / delta) / (2 * n))

for k in (1, 10, 100, 1000):
    print(k, round(float(tolleranza(k)), 4))
# -> 1 0.0429
# -> 10 0.0547
# -> 100 0.0644
# -> 1000 0.0728
```

Nella vincitrice tipica (lo $0{,}83$) il guadagno apparente è di tre punti
percentuali, e in un'estrazione come quella da $0{,}842$ supera i quattro
punti. Sono differenze prodotte interamente dal caso, eppure sono più ampie
della distanza fra molti modelli reali, e di molti miglioramenti annunciati.

Si noti che nella simulazione le cento varianti sbagliano in modo indipendente
l'una dall'altra, e per questo la sovrastima si manifesta per intero. Varianti
simili, invece, sbagliano spesso sulle stesse domande: la sovrastima allora si
riduce, ma non sparisce. Chi legge una classifica dovrebbe sempre chiedersi
quante varianti sono state provate prima di quella pubblicata.

## In pratica: le stesse garanzie su una distribuzione storta

```python
rng = np.random.default_rng(1)

# una distribuzione asimmetrica e con la coda lunga: niente campana
x = rng.exponential(scale=1.0, size=200_000)
mu, sigma = x.mean(), x.std()

for k in (2, 3):
    fuori = np.mean(np.abs(x - mu) >= k * sigma)
    print(k, round(fuori, 4), round(1 / k**2, 4))
# -> 2 0.0498 0.25
# -> 3 0.0184 0.1111
```

Per ciascun numero di larghezze il programma stampa la frazione di dati che
cade almeno a quella distanza dalla media, accanto al limite di Čebyšëv. [Il
limite è rispettato con larghissimo margine, come accade quasi sempre, e lo è
senza sapere che i dati seguono una distribuzione esponenziale]{.pt-matita}.
Sarebbe rispettato anche con dati costruiti apposta per metterlo in
difficoltà, perché vale qualunque sia la forma della distribuzione.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Se di una quantità che non può essere negativa si conosce soltanto la media,
  la frazione di casi che raggiungono una soglia non supera la media divisa
  per la soglia: in una sala con un reddito medio di trentamila euro, al più
  una persona su dieci ne guadagna trecentomila.
- Se si conosce anche la larghezza, almeno tre quarti dei dati stanno entro
  due larghezze dalla media, e almeno otto su nove entro tre. La regola vale
  qualunque forma abbiano i dati, e in questo sta tutta la sua forza; se la
  forma fosse una campana, le frazioni sarebbero il novantacinque e mezzo e il
  novantanove e sette per cento, e quella differenza misura quanto vale
  conoscere la forma.
- Se in più i valori stanno dentro un intervallo noto (le risposte giuste o
  sbagliate valgono zero oppure uno), la garanzia diventa molto più forte, e
  si può calcolare quante prove servono: per misurare un'accuratezza a meno di
  due punti, sbagliando al massimo una volta su venti, ne bastano circa
  quattromilaseicento. Questo numero non dipende da quanto è grande l'insieme
  da cui si estraggono le prove.
- Dimezzare la tolleranza quadruplica il numero di prove.
- Tutto questo vale per una misura sola. Se si provano cento varianti e si
  tiene la migliore, la vincitrice sembra migliore di quanto sia anche quando
  le varianti sono tutte identiche, e arriva a tre o quattro punti sopra il
  valore vero. I rimedi sono due: un secondo insieme di prova mai guardato,
  oppure un'asticella che si alza man mano che le varianti aumentano, e che da
  dieci varianti a mille si alza di meno del doppio.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Markov: per $X\ge 0$, $\Pr[X\ge a]\le \mathbb{E}[X]/a$. Usa soltanto la
  media ed è ottimale; l'ipotesi di non negatività è essenziale.
- Čebyšëv: $\Pr[|X-\mu|\ge k\sigma]\le 1/k^2$, che si ottiene applicando
  Markov a $(X-\mu)^2$. Applicata a $\bar{X}_n$, con
  $\mathrm{Var}(\bar{X}_n)=\sigma^2/n$, dimostra in tre righe la legge dei
  grandi numeri e spiega perché l'errore decresce come $1/\sqrt{n}$.
- Hoeffding: per $X_i\in[a,b]$ indipendenti,
  $\Pr[|\bar{X}_n-\mu|\ge\varepsilon]\le 2\exp(-2n\varepsilon^2/(b-a)^2)$,
  con decadimento esponenziale invece che polinomiale. Risolvendo rispetto a
  $n$ si ottiene $n \ge (b-a)^2\log(2/\delta)/(2\varepsilon^2)$: per
  $\varepsilon=0{,}02$ e $\delta=0{,}05$ su $[0,1]$, $n\ge 4612$ contro i
  $12\,500$ di Čebyšëv e i $2401$ dell'approssimazione normale.
- Disuguaglianza dell'unione: valutando $k$ ipotesi sullo stesso insieme, la
  tolleranza diventa $\varepsilon(k)=\sqrt{\log(2k/\delta)/(2n)}$, che cresce
  come $\sqrt{\log k}$. Controlla la maledizione del vincitore (*winner's
  curse*), e lo stesso calcolo sostiene i limiti di generalizzazione. La
  correzione si applica ai confronti fatti, non a quelli dichiarati.
```
`````

Le disuguaglianze di concentrazione dicono qualcosa di vero su distribuzioni
che non si conoscono. Il caso opposto è quello in cui il meccanismo è noto con
precisione: quando lo stato di un sistema dipende soltanto da dove si trovava
un istante prima, l'algebra lineare e la probabilità si incontrano, e alla
domanda «dove finirà il sistema, andando avanti per sempre?» si può dare una
risposta esatta.
