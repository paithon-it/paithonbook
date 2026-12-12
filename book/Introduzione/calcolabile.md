---
titolo_ricerca: "Calcolabilità: che cosa può calcolare un programma"
descrizione: "Che cosa si può calcolare davvero: dalla macchina con nastro e
  matita al problema che nessun programma risolve, partendo dal risultato di
  Gödel."
---
# Che cosa si può calcolare

Nel settembre del 1930, a Königsberg, negli stessi giorni si svolgono più
convegni. Il giorno 7, nella discussione finale di un incontro sui fondamenti
delle scienze esatte, prende la parola Kurt Gödel, un logico di ventiquattro
anni dell'Università di Vienna. Gödel annuncia di passaggio un risultato a cui
quasi nessuno dei presenti fa caso; il matematico John von Neumann, invece, ne
coglie subito la portata. Il giorno dopo, nella stessa città, parla David
Hilbert, uno dei matematici più influenti del suo tempo. La radio trasmette la
parte finale del suo discorso, che Hilbert chiude con una frase oggi incisa
sulla sua tomba a Gottinga: «Dobbiamo sapere, sapremo».

Il risultato annunciato da Gödel il giorno prima affermava che quella promessa
non si può mantenere del tutto. Più precisamente, si prenda un qualunque
insieme di regole per dimostrare affermazioni sui numeri, a due condizioni:
che le regole si possano elencare una per una e che non si contraddicano.
Anche così, resteranno affermazioni vere che quelle regole non riescono a
dimostrare.

Fra le altre cose, Hilbert chiedeva un procedimento meccanico capace di
decidere se un'affermazione, scritta nel linguaggio della logica, segue dagli
**assiomi**, cioè dalle verità da cui si parte. Davanti a un'affermazione come
«ogni numero pari maggiore di due è la somma di due numeri primi» (la
congettura di Goldbach), il procedimento avrebbe dovuto rispondere sempre, con
un sì o con un no. Hilbert aveva posto questa domanda nel 1928, insieme a
Wilhelm Ackermann, e la chiamava **problema della decisione**
(*Entscheidungsproblem*).

Per rispondere di no bisognava prima dare una definizione precisa di
procedimento meccanico, cioè di algoritmo: per sostenere che nessun
procedimento risolve il problema occorre sapere quali siano tutti i
procedimenti possibili. L'algoritmo di {doc}`Euclide </Introduzione/overview>`
ne è un esempio, non una definizione.
Alan Turing la diede nel 1936, con una macchina immaginaria
{cite}`turing1936computable`; quasi negli stessi mesi Alonzo Church ne diede
un'altra, equivalente {cite}`church1936unsolvable`. Da allora la parola
«calcolabile» ha un significato matematico, e si può dimostrare che certi
problemi non lo sono. [Un modello che impara resta un programma, e i limiti dei
programmi sono anche i suoi]{.pt-matita}.

## Una macchina con un nastro e una matita

`````{tab} Elementare

Turing non pensava a un computer, che nel 1936 non esisteva. Pensava a una
persona che esegue un calcolo con carta e matita, e si chiedeva in che cosa
consistesse, esattamente, il suo lavoro. La persona scrive e cancella simboli su
un foglio, ne guarda una piccola parte alla volta, e decide che cosa fare dopo
in base a ciò che vede e a ciò che ha in mente in quel momento. Tutto il
resto, osservava Turing, è superfluo.

La macchina immaginata da Turing riproduce esattamente questo lavoro, ridotto
all'essenziale. Ha un **nastro** lungo quanto serve, diviso in caselle: ogni
casella contiene un simbolo oppure è bianca, cioè vuota. Sul nastro si muove
una **testina**, che guarda una sola casella alla volta. Ciò che la persona
«ha in mente» diventa lo **stato** della macchina, indicato con una parola.
Infine la macchina segue una tabella di regole, scritte tutte nella stessa
forma: «se sei nello stato *vai* e leggi un 1, scrivi 1, spostati di una
casella a destra e resta nello stato *vai*». Quando per la situazione in cui
si trova non c'è nessuna regola, la macchina si ferma.

Con sei regole di questo tipo, ad esempio, la macchina somma uno a un numero
scritto in cifre binarie, cioè con i soli 0 e 1. In binario ogni posizione vale
il doppio di quella alla sua destra: $1011$ vale otto, più zero, più due, più
uno, cioè undici ({numref}`fig-nastro-e-testina`). Il procedimento è quello
dell'addizione in colonna: si parte dall'ultima cifra a destra e, se sommando
uno si ottiene due (in binario $10$), si scrive 0 e si porta uno. La macchina,
però, vede una casella alla volta, e deve prima andare a cercare l'ultima
cifra.

Dette a parole, le regole sono queste. La testina parte dalla prima cifra a
sinistra, nello stato *vai*. In questo stato la macchina riscrive la cifra che
legge (uno 0 o un 1) e si sposta a destra; quando trova la casella bianca,
torna indietro di una casella e passa allo stato *riporto*. Nello stato
*riporto* un 1 diventa 0 e la testina si sposta a sinistra, mentre uno 0, o
una casella bianca, diventa 1. In quel caso la macchina passa allo stato
*fine*, per il quale non c'è nessuna regola, e si ferma. Partendo da $1011$,
undici, la macchina arriva così a $1100$, dodici, in otto passi.

Il passo decisivo di Turing è un altro: le regole di una macchina si
possono scrivere sul nastro, come simboli fra gli altri. Turing costruì quindi
una macchina che legge quelle regole e le esegue. È una macchina
**universale**: imita qualunque altra macchina, purché le si dia la sua
descrizione. Le sue regole sono poche e fisse, e dicono soltanto come leggere
le regole scritte sul nastro e come applicarle. [È l'idea del computer che
esegue programmi diversi senza cambiare un solo filo dei suoi
circuiti]{.pt-matita}, e Turing la ebbe più di dieci anni prima che ne venisse
costruito uno.

Resta una domanda: questa macchina così semplice sa calcolare tutto ciò che si
può calcolare con un procedimento? Una parte della risposta si può dimostrare.
I linguaggi di programmazione di oggi, Python compreso, sanno fare le stesse
cose della macchina, né una di più né una di meno, perché ciascuno di essi sa
imitare la macchina e la macchina sa imitare ciascuno di essi. Non si può
invece escludere con una dimostrazione che esista un procedimento che né la
macchina né questi linguaggi sappiano imitare: l'idea di procedimento viene
dall'esperienza e non ha una definizione matematica. Di fatto, nessuno ne ha
mai trovato uno.

Un sistema che sa imitare una macchina di Turing si dice **Turing-completo**,
a una condizione: che gli si dia tutta la memoria che richiede. Un computer
reale ne ha una quantità finita, e davanti a un calcolo abbastanza lungo si
ferma per esaurimento della memoria, mentre la macchina di Turing, con il suo
nastro senza fine, andrebbe avanti.

`````

`````{tab} Superiore

**Definizione (macchina di Turing).** Una macchina di Turing è una tupla
$M=(Q,\Sigma,\Gamma,\sqcup,\delta,q_0,F)$: un
insieme finito di stati $Q$, un alfabeto finito di nastro $\Gamma$ che contiene
il simbolo bianco $\sqcup$ e l'alfabeto d'ingresso
$\Sigma\subseteq\Gamma\setminus\{\sqcup\}$, lo stato iniziale $q_0$, gli stati
di arresto $F\subseteq Q$ e la funzione di transizione (parziale)

$$
\delta : (Q\setminus F)\times\Gamma \to Q\times\Gamma\times\{-1,0,+1\},
$$

che a ogni coppia (stato, simbolo letto) associa il nuovo stato, il simbolo da
scrivere e lo spostamento della testina. Una *configurazione* è la terna
(stato, contenuto del nastro, posizione), e un passo di calcolo la trasforma
secondo $\delta$. Si dice che $M$ si arresta su $x$ se, partendo da
$(q_0, x, 0)$, raggiunge una configurazione in cui $\delta$ non è definita,
come accade in ogni stato di $F$. Una funzione $f$ è **calcolabile** se esiste
una macchina che, partendo dalla codifica di $x$ sul nastro, si arresta se e
solo se $f(x)$ è definita, e in quel caso lascia sul nastro la codifica di
$f(x)$.

L'articolo di Turing del 1936 fu ricevuto dalla London Mathematical Society il
28 maggio e letto il 12 novembre. La sua prima macchina d'esempio ha quattro
stati e stampa la successione $0\,1\,0\,1\ldots$ senza fermarsi mai. Turing
chiama gli stati *m-configurazioni* e li indica con lettere in fraktur:
$\mathfrak{b}$, $\mathfrak{c}$, $\mathfrak{e}$, $\mathfrak{k}$.

Il risultato decisivo è la **macchina universale** $U$. Codificata ogni
macchina come una stringa $\langle M\rangle$, esiste una macchina $U$ tale che
$U(\langle M\rangle, x)$ si arresta se e solo se $M(x)$ si arresta, e in quel
caso produce la stessa uscita. In altri termini, [il programma diventa un
dato, ed è questo lo schema concettuale del calcolatore a programma
memorizzato]{.pt-matita}.

La **tesi di Church-Turing** afferma che le funzioni calcolabili da un
procedimento effettivo sono esattamente quelle calcolabili da una macchina di
Turing, o, in modo equivalente, quelle $\lambda$-definibili (Church) o
ricorsive generali (Gödel, Herbrand, Kleene). Il nome «tesi di Church» si deve
a Kleene (1952), e quello composto compare nel suo testo del 1967. La tesi non
è un teorema, perché uno dei due lati, la nozione di procedimento effettivo, è
informale; a suo favore stanno tuttavia le equivalenze dimostrate fra tutti i
formalismi proposti.

Un modello è **Turing-completo** se simula ogni macchina di Turing. Per un
computer fisico, che ha memoria finita, la simulazione vale fino
all'esaurimento della memoria, e per un modello a precisione finita
l'affermazione richiede cautela. È il caso del {doc}`Transformer
</Transformers/tendenzefuture>`, la cui completezza è dimostrata sotto le
ipotesi di precisione e lunghezza illimitate.

`````

```{figure} ../figures/nastro-e-testina.svg
:name: fig-nastro-e-testina
:alt: "Animazione: un nastro di caselle con scritto 1011; una testina a triangolo si sposta di casella in casella verso destra fino alla prima casella bianca, poi torna indietro trasformando i due 1 finali in 0 e lo 0 in 1. Sotto il nastro il nome dello stato cambia da vai a riporto a fine. Alla fine sul nastro c'è 1100 e la testina è ferma sulla seconda casella."
:width: 90%

La macchina che somma uno: sei regole, due stati di lavoro e uno di arrivo.
Va fino in fondo al numero, poi torna indietro portandosi dietro il riporto, e
si ferma quando lo lascia su uno 0. Da $1011$ (undici) a $1100$ (dodici) in
otto passi.
```

Le sei regole della figura sono scritte nella tabella `incremento`, una per
riga: a sinistra lo stato e il simbolo letto, a destra il simbolo da scrivere,
lo spostamento (`+1` a destra, `-1` a sinistra, `0` fermo) e lo stato nuovo.
La funzione `esegui` applica le regole finché ne trova una adatta alla
situazione. Dopo la macchina che somma uno, il programma esegue la prima
macchina dell'articolo di Turing, che non si ferma mai.

```python
def esegui(regole, nastro, stato, passi_max=1000, mostra=False):
    """Una macchina di Turing. `regole` dice, per ogni coppia (stato, simbolo
    letto), che cosa scrivere, dove spostare la testina (-1 a sinistra, +1 a
    destra, 0 ferma) e in quale stato passare. Senza una regola la macchina si
    ferma. Restituisce il nastro, i passi fatti e se si è fermata."""
    caselle = dict(enumerate(nastro))            # le caselle scritte; il resto è bianco
    testina = 0
    leggi = lambda: "".join(caselle.get(i, " ")
                            for i in range(min(caselle, default=0),
                                           max(caselle, default=-1) + 1)).strip()
    for passo in range(passi_max):
        letto = caselle.get(testina, " ")
        if (stato, letto) not in regole:
            return leggi(), passo, True
        caselle[testina], sposta, stato = regole[(stato, letto)]
        testina += sposta
        if mostra:
            print(f"  dopo il passo {passo + 1}: {leggi():<5} stato {stato}")
    return leggi(), passi_max, False

# aggiungere uno a un numero scritto in binario: si va in fondo, poi si torna
# indietro cambiando gli 1 in 0 finché non si trova uno 0 o una casella bianca
incremento = {
    ("vai", "0"): ("0", +1, "vai"),
    ("vai", "1"): ("1", +1, "vai"),
    ("vai", " "): (" ", -1, "riporto"),
    ("riporto", "1"): ("0", -1, "riporto"),
    ("riporto", "0"): ("1", 0, "fine"),
    ("riporto", " "): ("1", 0, "fine"),
}
nastro, passi, fermata = esegui(incremento, "1011", "vai", mostra=True)
print(f"1011 + 1 = {nastro}, in {passi} passi")
print(f"111 + 1 = {esegui(incremento, '111', 'vai')[0]}")

# la prima macchina dell'articolo di Turing (1936): quattro stati, b, c, e, k,
# che stampano 0 e 1 alternati lasciando una casella vuota fra una cifra e l'altra
macchina_I = {
    ("b", " "): ("0", +1, "c"),
    ("c", " "): (" ", +1, "e"),
    ("e", " "): ("1", +1, "k"),
    ("k", " "): (" ", +1, "b"),
}
nastro, passi, fermata = esegui(macchina_I, "", "b", passi_max=16)
print(f"macchina I dopo {passi} passi: {nastro!r}; si è fermata? {fermata}")
```

```text
  dopo il passo 1: 1011  stato vai
  dopo il passo 2: 1011  stato vai
  dopo il passo 3: 1011  stato vai
  dopo il passo 4: 1011  stato vai
  dopo il passo 5: 1011  stato riporto
  dopo il passo 6: 1010  stato riporto
  dopo il passo 7: 1000  stato riporto
  dopo il passo 8: 1100  stato fine
1011 + 1 = 1100, in 8 passi
111 + 1 = 1000
macchina I dopo 16 passi: '0 1 0 1 0 1 0 1'; si è fermata? False
```

Se non la si interrompe, la macchina dell'articolo di Turing continua a
scrivere per sempre, e lo si capisce dalle sue quattro regole. Ciascuna regola
scrive una cifra oppure salta una casella, sposta la testina a destra e passa
allo stato successivo; dall'ultimo stato si torna al primo, in cerchio, e la
macchina non arriva mai in uno stato privo di regole. Di questa macchina si sa
dunque che non si fermerà; non esiste invece un programma che, data una
macchina qualunque, sappia dire se si fermerà.

## La domanda che nessun programma risolve

L'algoritmo di Euclide si ferma sempre, e lo si può dimostrare: il secondo
numero diminuisce a ogni passo, e non può diminuire per sempre. Il **problema
della fermata** (*halting problem*) pone la stessa domanda in generale: chiede
se esista un procedimento che, data una qualunque macchina e il suo ingresso,
cioè i dati da cui parte, dica sempre se quella macchina si fermerà.

`````{tab} Elementare

Supponiamo che qualcuno sostenga di aver scritto il Profeta, un programma che
risponde a questa domanda. Gli si dà un programma qualunque, insieme al suo
ingresso, e il Profeta risponde «si ferma» oppure «gira per sempre», senza
sbagliare mai.

Un programma, come si è visto con la macchina universale, si può scrivere sul
nastro e passare a un altro programma come se fosse un dato. Si può quindi
scrivere un secondo programma, il Dispetto, costruito apposta per smentire il
Profeta.

Il Dispetto riceve un programma, chiede al Profeta che cosa farebbe quel
programma se ricevesse come ingresso la propria descrizione, e fa il
contrario. Se il Profeta dice «si ferma», il Dispetto entra in un ciclo senza
fine; se dice «gira per sempre», il Dispetto si ferma subito.

Ora si dia al Dispetto, come ingresso, la sua stessa descrizione. Se il
Profeta dice che il Dispetto si ferma, il Dispetto gira per sempre; se dice
che gira per sempre, il Dispetto si ferma. In tutti e due i casi il Profeta
sbaglia. La costruzione funziona con qualunque Profeta: se qualcuno ne scrive
uno, gli si può opporre il suo Dispetto. Quindi [un Profeta che non sbaglia
mai non può esistere]{.pt-matita}, per quanto abile sia chi prova a scriverlo.

Questo risultato risponde anche alla domanda di Hilbert. Se esistesse il
procedimento che decide se un'affermazione segue dagli assiomi, basterebbe
sottoporgli l'affermazione «questa macchina, con questo ingresso, si ferma»:
quel procedimento farebbe il lavoro del Profeta, e il Profeta non esiste.

Non ne segue che non si sappia mai se un programma si ferma. Metà della
domanda, anzi, è facile: se il programma si ferma, basta lasciarlo girare e
prima o poi lo si vede. La difficoltà sta nell'altra metà, perché «non si è
ancora fermato» non vuol dire «non si fermerà mai». Per alcuni programmi, come
l'algoritmo di Euclide, la risposta si ottiene con una dimostrazione.

Il Dispetto mostra però che non esiste un metodo unico valido per tutti i
programmi. Ci sono perfino procedimenti di poche righe di cui nessuno sa dire se
si fermino partendo da qualunque numero. Eccone uno: il procedimento prende un
numero; se è pari lo dimezza, se è dispari lo triplica e aggiunge uno, e ripete
finché arriva a 1. Partendo da $27$, ad esempio, servono $111$ passi, e il
numero sale fino a $9232$ prima di scendere. Nessuno ha mai trovato un numero
da cui non si arrivi a 1, ma nessuno ha mai dimostrato che un numero così non
esista.

L'impossibilità del Profeta riguarda anche i programmi che imparano. Qualunque
domanda non banale su che cosa farà un programma ha la stessa sorte: non esiste
un controllore universale che la risolva per tutti i programmi. Il limite vale
per le domande sul comportamento del programma («dirà mai una parolaccia?»), non
per quelle su come è scritto («quante righe ha?»). I casi particolari si
possono controllare, e lo si fa, ma una garanzia che valga in generale non
c'è.

`````

`````{tab} Superiore

Sia $\mathrm{HALT}=\{\langle M,x\rangle : M \text{ si arresta su } x\}$.
**Teorema** (Turing, 1936, nella forma moderna): [$\mathrm{HALT}$ non è
decidibile]{.pt-matita}. Infatti, se una macchina $H$ decidesse
$\mathrm{HALT}$, si potrebbe costruire la macchina $D$ che, su ingresso
$\langle M\rangle$, esegue $H(\langle M,\langle M\rangle\rangle)$ e poi entra in
un ciclo infinito se la risposta è «si arresta», mentre si arresta altrimenti.
Eseguita su $\langle D\rangle$, questa macchina darebbe la contraddizione
$D(\langle D\rangle)\downarrow \iff D(\langle D\rangle)\uparrow$. È l'argomento
diagonale di Cantor: le macchine si possono enumerare, e $D$ differisce dalla
$n$-esima sul suo stesso indice. $\mathrm{HALT}$ è però **semidecidibile**
(ricorsivamente enumerabile): basta eseguire $M$ su $x$ e rispondere quando si
arresta. Il complemento non lo è.

Turing formulò il risultato in altri termini. Nel suo articolo chiama
*circolare* una macchina che stampa soltanto un numero finito di cifre, perché
si blocca oppure perché continua a muoversi senza stamparne altre, e dimostra
che nessuna macchina sa decidere, data una descrizione, se sia quella di una
macchina non circolare. La formulazione in termini di arresto si deve a Kleene
(1952), e il nome *halting problem* a Davis (1958).

Dall'insolubilità della fermata segue la risposta negativa
all’*Entscheidungsproblem*: una formula del primo ordine può codificare
l'enunciato «$M$ si arresta su $x$», quindi un procedimento che decidesse la
validità delle formule deciderebbe anche $\mathrm{HALT}$.

Il **teorema di Rice** {cite}`rice1953classes` generalizza il risultato: ogni
proprietà non banale della funzione calcolata da un programma (e non del suo
testo) è indecidibile. Non esiste quindi un verificatore generale del
comportamento di un programma. Dall'indecidibilità della fermata segue anche
che la {doc}`complessità di Kolmogorov </AutoSupervisione/capire-e-accorciare>`,
cioè la lunghezza del programma più corto che produce una data stringa, non è
calcolabile.

La congettura di Collatz, ancora aperta, mostra che l'arresto è una domanda
difficile anche per programmi minuscoli. Secondo la congettura,
l'iterazione $n\mapsto n/2$ per $n$ pari, $n\mapsto 3n+1$ per $n$ dispari,
raggiunge $1$ partendo da ogni intero positivo. Al computer è stata verificata
per tutti gli interi fino ad almeno $2^{68}$ {cite}`barina2021convergence`, ma
non ne esiste una dimostrazione.

`````

Il calcolo di Collatz, scritto in Python, conta i passi necessari per alcuni
numeri di partenza e cerca, fra i numeri sotto diecimila, quello che ne
richiede di più.

```python
def collatz(n):
    """Pari: dimezza. Dispari: triplica e aggiungi uno. Fino a 1, se ci arriva."""
    passi, massimo = 0, n
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        passi, massimo = passi + 1, max(massimo, n)
    return passi, massimo

for n in (6, 7, 27):
    passi, massimo = collatz(n)
    print(f"partendo da {n}: arriva a 1 in {passi} passi, salendo fino a {massimo}")
record = max(range(1, 10_000), key=lambda n: collatz(n)[0])
print(f"sotto 10 000 il cammino più lungo parte da {record}: {collatz(record)[0]} passi")
```

```text
partendo da 6: arriva a 1 in 8 passi, salendo fino a 16
partendo da 7: arriva a 1 in 16 passi, salendo fino a 52
partendo da 27: arriva a 1 in 111 passi, salendo fino a 9232
sotto 10 000 il cammino più lungo parte da 6171: 261 passi
```

Si può soltanto controllare un numero alla volta, e ogni volta si arriva a 1;
per quanti numeri si provino, però, non si ottiene una dimostrazione.

## Una frase che parla di sé

Il risultato annunciato da Gödel a Königsberg riguarda i **sistemi formali**.
Un sistema formale è composto da un elenco di affermazioni di partenza, gli
assiomi, e da regole con cui se ne ricavano altre in modo meccanico, i
teoremi. Il gioco MIU di Hofstadter ne è un esempio in miniatura, con un solo
assioma e quattro regole. Il **teorema di incompletezza** di Gödel
{cite}`godel1931formal` afferma che in ogni sistema formale abbastanza ricco da
contenere l'aritmetica, e che non si contraddica, esiste un'affermazione vera
che il sistema non riesce a dimostrare.

`````{tab} Elementare

Douglas Hofstadter, nel libro *Gödel, Escher, Bach*, fa giocare il lettore con
un sistema minuscolo {cite}`hofstadter1979godel`. Ci sono tre lettere, M, I e
U, una stringa di partenza, MI, e quattro regole per produrre stringhe nuove.
Se una stringa finisce con I, le si può aggiungere in fondo una U; ciò che
segue la M si può raddoppiare (da MIU si passa a MIUIU); tre I di fila si
possono sostituire con una U; due U di fila si possono cancellare. Il gioco
chiede se, partendo da MI, si possa arrivare a MU.

Si può giocare per ore senza mai ottenere MU. Giocare, però, non basta a
concludere niente, perché la mossa giusta potrebbe essere la prossima.

La risposta arriva uscendo dal gioco e guardando le regole dall'esterno: si
conta quante I contiene ogni stringa. MI ne contiene una. La prima e la quarta
regola non cambiano il numero di I; la seconda lo raddoppia, e il doppio di un
numero è multiplo di tre solo se lo era già; la terza ne toglie tre, e
togliere tre non cambia il resto della divisione per tre. Partendo da una I,
quindi, nessuna di queste mosse porta mai a un numero di I che sia multiplo di
tre. Poiché MU ne contiene zero, che è un multiplo di tre, MU non si può
raggiungere.

Una proprietà che nessuna regola può far perdere si chiama **invariante**: nel
gioco MIU l'invariante è che il numero di I non sia un multiplo di tre.

Anche Gödel traduce le frasi in numeri, come il conteggio delle I traduceva le
stringhe del gioco; i numeri di Gödel, però, stanno dentro il sistema, che così
può parlare di sé. In concreto, Gödel assegna a ogni simbolo della matematica
un numero, e a ogni frase il numero che si ottiene combinando quelli dei suoi
simboli. La combinazione è fatta in modo che dal numero si possa sempre
risalire alla frase, come in una biblioteca dal numero di una scheda si risale
al libro.

A quel punto l'aritmetica, che parla di numeri, può parlare anche delle
proprie frasi e delle proprie dimostrazioni. Ad esempio, l'affermazione «la
frase numero 12 si ricava dalla numero 5» diventa una relazione fra i numeri 12
e 5, che l'aritmetica sa scrivere. Gödel costruisce allora una frase che, letta
attraverso questa numerazione, dice «la frase numero tale non si può
dimostrare», e quel numero è proprio il suo. Che una frase possa contenere il
proprio numero sembra un trucco, e dimostrare che è possibile è la parte
tecnica del lavoro di Gödel.

La frase di Gödel è il paradosso del mentitore («questa frase è falsa») con una
parola cambiata: «falsa» diventa «non dimostrabile», e al posto della
contraddizione si ottiene un risultato. Se la frase si potesse dimostrare, il
sistema, che sa controllare le proprie dimostrazioni, dimostrerebbe anche che
la frase si può dimostrare, cioè il contrario di ciò che la frase dice, e si
contraddirebbe. Quindi [se il sistema non si contraddice, la frase non si può
dimostrare; e poiché dice proprio questo, la frase è vera]{.pt-matita}: è una
verità che il sistema non raggiunge.

Aggiungere quella frase alle regole del sistema non risolve il problema,
perché il sistema nuovo ha a sua volta una frase nuova che non sa dimostrare.
Hofstadter chiama **strano anello** (*strange loop*) questo tornare su sé
stessi: si sale di livello e ci si ritrova al punto di partenza.

Gödel dimostrò anche un secondo risultato: un sistema abbastanza ricco, se non
si contraddice, non riesce a dimostrare di non contraddirsi. La garanzia della
sua coerenza, quindi, deve venire dall'esterno.

`````

`````{tab} Superiore

Sia $T$ una teoria del primo ordine, con assiomi ricorsivamente enumerabili,
che interpreti l'aritmetica di Robinson. La **numerazione di Gödel** associa a
ogni simbolo $s$ un intero positivo $\#s$ e a ogni sequenza di simboli
$s_1\dots s_k$ il numero $\prod_{i=1}^{k} p_i^{\,\#s_i}$, dove $p_i$ è
l’$i$-esimo numero primo. Poiché la fattorizzazione in numeri primi è unica, la
codifica è invertibile; una dimostrazione, che è una sequenza di formule, si
codifica allo stesso modo.

Il predicato «$y$ è il codice di una dimostrazione della formula di codice
$x$» è allora rappresentabile in $T$ da una formula $\mathrm{Prf}_T(y,x)$, e si
pone $\mathrm{Prov}_T(x)\equiv\exists y\,\mathrm{Prf}_T(y,x)$. Il **lemma di
diagonalizzazione** garantisce che per ogni formula $\varphi(x)$ esista un
enunciato $G$ tale che $T\vdash G\leftrightarrow\varphi(\ulcorner G\urcorner)$.
In particolare, con $\varphi(x)=\neg\mathrm{Prov}_T(x)$ si ottiene l'enunciato
di Gödel.

**Primo teorema di incompletezza.** Se $T$ è coerente, $T\nvdash G$; se $T$ è
$\omega$-coerente, anche $T\nvdash\neg G$. Gödel dimostrò il teorema sotto
l'ipotesi di $\omega$-coerenza; Rosser (1936), con un enunciato modificato, la
ridusse alla sola coerenza.

**Secondo teorema.** Se $T$ è coerente, non dimostra l'enunciato
$\mathrm{Con}_T$ che formalizza la propria coerenza, purché $\mathrm{Prov}_T$
sia costruito nel modo naturale, cioè soddisfi le condizioni di derivabilità di
Hilbert, Bernays e Löb.

Gödel stesso, nell'introduzione dell'articolo, nota l'analogia con le antinomie
di Richard e del mentitore. La differenza è che «vero» non è definibile
nell'aritmetica (Tarski), mentre «dimostrabile» lo è, e per questo
l'antinomia diventa un teorema.

L'incompletezza, nella forma «esiste un enunciato vero che $T$ non dimostra»,
segue anche dall'insolubilità della fermata, e per questa via basta l'ipotesi
di coerenza. Se ogni enunciato vero della forma «$M$ non si arresta su $x$»
fosse dimostrabile in $T$, infatti, si potrebbe decidere $\mathrm{HALT}$
simulando $M$ su $x$ e, in parallelo, enumerando le dimostrazioni di $T$ in
cerca di quella negazione. Se $M$ si arresta lo rivela la simulazione; se non
si arresta, prima o poi arriva la dimostrazione. La risposta, poi, sarebbe
giusta: quando $M$ si arresta, l'enunciato che lo afferma è $\Sigma_1$ e vero,
quindi dimostrabile nell'aritmetica di Robinson e in $T$, e una $T$ coerente
non ne dimostra anche la negazione.

Il sistema MIU di Hofstadter illustra in piccolo il ragionamento
metamatematico: la domanda «MU è un teorema?» non si risolve derivando, ma con
un invariante del sistema. Consideriamo il numero di I modulo $3$, che
nell'assioma vale $1$. La regola che raddoppia manda $1\mapsto 2$ e
$2\mapsto 1$, quella che toglie tre I lo conserva, e le altre non lo
modificano. Questo resto rimane quindi diverso da zero in ogni teorema, e MU,
in cui vale zero, non è un teorema.

`````

Un programma può giocare al MIU soltanto per enumerazione: genera tutte le
stringhe che le regole raggiungono partendo da MI, senza mai superare dodici
lettere, e per ciascuna divide per tre il numero di I e ne calcola il resto.

```python
# il gioco MIU di Hofstadter: si parte da MI e si applicano quattro regole
def figli(s):
    if s.endswith("I"):
        yield s + "U"                            # regola I:   xI  -> xIU
    yield s + s[1:]                              # regola II:  Mx  -> Mxx
    for i in range(len(s) - 2):
        if s[i:i + 3] == "III":
            yield s[:i] + "U" + s[i + 3:]        # regola III: III -> U
    for i in range(len(s) - 1):
        if s[i:i + 2] == "UU":
            yield s[:i] + s[i + 2:]              # regola IV:  UU  -> niente

teoremi, frontiera = {"MI"}, ["MI"]
while frontiera:
    nuovi = [t for s in frontiera for t in figli(s) if len(t) <= 12 and t not in teoremi]
    teoremi.update(nuovi)
    frontiera = list(dict.fromkeys(nuovi))
print(f"stringhe ottenute da MI, lunghe al più 12: {len(teoremi)}")
print(f"MU fra queste? {'MU' in teoremi}")
resti = {t.count('I') % 3 for t in teoremi}
print(f"resti del numero di I diviso 3, su tutte: {sorted(resti)}")
```

```text
stringhe ottenute da MI, lunghe al più 12: 216
MU fra queste? False
resti del numero di I diviso 3, su tutte: [1, 2]
```

La ricerca non trova MU fra le 216 stringhe, ma da sola non potrebbe dire di
più: una stringa più lunga di dodici lettere, accorciata con le regole III e
IV, potrebbe ancora arrivare a MU. A chiudere la questione è l'invariante. I
resti stampati mostrano che su quelle 216 stringhe il resto non vale mai zero,
e il ragionamento sulle regole spiega perché non lo varrà mai, su nessuna
stringa.

## Che cosa non se ne ricava

Nel 1961 il filosofo John Lucas sostenne che il teorema di Gödel dimostra che
la mente umana non è una macchina {cite}`lucas1961minds`, e Roger Penrose ha
ripreso l'argomento in due libri. Il ragionamento ha l'aspetto di una
dimostrazione, ma è uno degli usi impropri più frequenti del teorema
{cite}`franzen2005godel`.

`````{tab} Elementare

L'argomento di Lucas procede così. Se la mente fosse una macchina, sarebbe un
sistema di regole, e quel sistema avrebbe la sua frase di Gödel, che il sistema
non riesce a dimostrare. Noi però, guardando quella frase, vediamo che è vera.
Quindi facciamo una cosa che la macchina non fa, e non siamo quella macchina.

Il punto debole sta nelle parole «vediamo che è vera». La frase di Gödel è
vera solo se il sistema non si contraddice mai. Nella logica, infatti, da una
contraddizione segue ogni affermazione: un sistema che si contraddice dimostra
qualunque cosa, compresa la frase di Gödel, e il ragionamento che la mostrava
vera non regge più.
Per «vedere» che la frase è vera, quindi, [bisogna sapere che il sistema è
senza contraddizioni]{.pt-matita}.

Il secondo risultato di Gödel, però, afferma proprio che un sistema abbastanza
ricco, se non si contraddice, non riesce a dimostrare questo di sé stesso. Se
la mente fosse un sistema di regole complicato come un cervello, nemmeno lei
saprebbe dimostrare di non contraddirsi mai; e chi conosce un po’ le persone
ha buone ragioni per dubitarne.

Turing aveva già risposto a un argomento di questo tipo nel 1950, prima di
Lucas. Che ogni singola macchina abbia dei limiti è dimostrato; che la mente
umana non ne abbia è stato soltanto affermato. Inoltre, chi trova la domanda
che mette in difficoltà una macchina non ha battuto tutte le macchine: ce ne
può essere un'altra che risponde a quella domanda, e che avrà a sua volta una
domanda capace di metterla in difficoltà.

`````

`````{tab} Superiore

L'argomento di Lucas è il seguente: se una mente $\mathcal{M}$ fosse una
macchina, sarebbe descritta da un sistema formale $T_{\mathcal{M}}$; la mente
riconosce come vero $G_{T_{\mathcal{M}}}$, che $T_{\mathcal{M}}$ non dimostra;
dunque la mente supera ogni macchina. Il passaggio che non regge è il secondo:
$G_T$ è vero se $T$ è coerente, e l'argomento richiede che la mente sappia che
$T_{\mathcal{M}}$ è coerente. Per il secondo teorema, però, se
$T_{\mathcal{M}}$ è coerente non dimostra $\mathrm{Con}_{T_{\mathcal{M}}}$;
l'argomento presuppone quindi che la mente conosca la coerenza di un sistema
di complessità arbitraria che la descrive, cioè presuppone la conclusione.

Questa è l'obiezione di Putnam {cite}`putnam1960minds`, e Benacerraf
{cite}`benacerraf1967god` ne ha dato la forma più discussa: al più, se la mente
è una macchina, non può sapere quale macchina sia.

La replica di Turing sta nell'articolo del 1950 {cite}`turing1950computing`,
fra le obiezioni al gioco dell'imitazione (la terza, quella «matematica»). I
limiti di ogni macchina *particolare* sono dimostrati; che l'intelletto umano
ne sia privo, invece, è stato soltanto affermato. Inoltre, quando una
macchina sbaglia la risposta alla domanda critica, «potrebbero esserci uomini
più bravi di qualunque macchina data, ma potrebbero anche esserci altre
macchine più brave ancora».
Hofstadter, in *Gödel, Escher, Bach*, giudica l'argomentazione di Lucas
«erronea», ma in un modo che trova «affascinante».

In definitiva, i teoremi limitativi affermano che nessun sistema formale
coerente e abbastanza ricco decide tutta l'aritmetica, e che nessun programma
decide il comportamento di tutti i programmi; [nulla, in essi, dimostra una
differenza fra menti e macchine]{.pt-matita}.

`````

I risultati sui limiti dei sistemi formali e dei programmi prendono il nome di
**teoremi limitativi**. Da essi viene anche una lezione di metodo: a volte la
risposta a una domanda si trova soltanto guardando il sistema dall'esterno,
così come l'invariante del gioco MIU ha risolto una domanda che nessuna
ricerca poteva risolvere.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Turing ha dato un senso preciso alla parola «algoritmo»: è un algoritmo
  tutto ciò che sa fare una macchina con un nastro, una testina e una tabella
  di regole. Una sola macchina, quella universale, imita tutte le altre
  leggendone le regole.
- Nessun programma può dire, per ogni programma, se si fermerà: il Profeta e il
  Dispetto si contraddicono. Per alcuni programmi lo si può sapere, per tutti
  insieme no. Di qui la risposta negativa alla domanda di Hilbert.
- In ogni sistema di regole abbastanza ricco e senza contraddizioni c'è una
  frase vera che il sistema non dimostra (Gödel). Non ne segue che la mente non
  sia una macchina: per vedere quella verità bisogna sapere di non
  contraddirsi, e il sistema non può dimostrarlo di sé.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Macchina di Turing $M=(Q,\Sigma,\Gamma,\sqcup,\delta,q_0,F)$; esiste la
  macchina universale; la tesi di Church-Turing identifica il calcolabile
  effettivo con il Turing-calcolabile (tesi, non teorema).
- $\mathrm{HALT}$ è semidecidibile e non decidibile (diagonale), e ne segue il
  no all’*Entscheidungsproblem*; Rice: ogni
  proprietà semantica non banale è indecidibile; la complessità di Kolmogorov
  non è calcolabile.
- Gödel: $T$ coerente, r.e., che interpreti l'aritmetica, è incompleta
  (Rosser: basta la coerenza) e non dimostra $\mathrm{Con}_T$. L'argomento di
  Lucas presuppone che la mente conosca la coerenza del sistema che la
  descrive, che per il secondo teorema quel sistema non dimostra da sé: la
  premessa contiene la conclusione (Putnam, Benacerraf).
```
`````

Questi limiti non dipendono dalla potenza del computer né dalla bravura di chi
programma, perché valgono per ogni procedimento meccanico, compresi i modelli
che imparano dai dati, che restano programmi. Affermano che non
esiste un verificatore generale del comportamento di tutti i programmi; non
affermano che un modello fissato, su ingressi di lunghezza limitata,
sia impossibile da controllare.

Un modello così si può controllare, ma in generale il costo è alto. Ad
esempio, verificare una proprietà di una rete neurale con attivazioni ReLU è
un problema NP-completo {cite}`katz2017reluplex`, cioè un problema per cui
ogni metodo noto, nel caso peggiore, ha un costo che cresce in modo
esponenziale con la dimensione della rete. Dentro questi confini resta
comunque un territorio vastissimo: quello delle macchine che si muovono nel
mondo e decidono dove mettere le ruote, di cui si occupa la sezione sulla
{doc}`robotica <applicazioni>`.
