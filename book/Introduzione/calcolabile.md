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

Secondo il risultato annunciato da Gödel il giorno prima, però, nessun insieme
fissato di regole basta a mantenere quella promessa. Più precisamente, si
prenda un qualunque insieme di regole per dimostrare affermazioni sui numeri, a
due condizioni: che le regole si possano elencare una per una e che non si
contraddicano. Anche così, resteranno affermazioni vere che quelle regole non
riescono a dimostrare.

Fra le altre cose, Hilbert chiedeva un procedimento meccanico capace di
decidere se un'affermazione, scritta nel linguaggio della logica, segue dagli
**assiomi**, cioè dalle verità da cui si parte. Davanti a un'affermazione come
«ogni numero pari maggiore di due è la somma di due numeri primi» (la
congettura di Goldbach), il procedimento avrebbe dovuto rispondere sempre, con
un sì o con un no. Hilbert aveva posto questa domanda nel 1928, insieme a
Wilhelm Ackermann, e la chiamava **problema della decisione**
(*Entscheidungsproblem*).

La risposta è che un procedimento del genere non esiste. Per dimostrarlo, però,
bisognava prima definire con precisione che cosa sia un procedimento meccanico,
cioè un algoritmo: solo sapendo quali siano tutti i procedimenti possibili si
può sostenere che nessuno risolve il problema. L'algoritmo di {doc}`Euclide
</Introduzione/overview>` ne è un esempio, non una definizione. Alan Turing
diede la definizione nel 1936, con una macchina immaginaria
{cite}`turing1936computable`; quasi negli stessi mesi Alonzo Church ne diede
un'altra, equivalente {cite}`church1936unsolvable`. Da allora la parola
«calcolabile» ha un significato matematico, e si può dimostrare che certi
problemi non lo sono. [Un modello che impara resta un programma, e i limiti dei
programmi sono anche i suoi]{.pt-matita}.

## Una macchina con un nastro e una matita

`````{tab} Elementare

Turing non pensava a un computer, che nel 1936 non esisteva. Pensava a una
persona che esegue un calcolo con carta e matita, e si chiedeva in che cosa
consistesse, esattamente, il suo lavoro. La persona scrive e cancella simboli
su un foglio, ne guarda una piccola parte alla volta, e decide che cosa fare
dopo in base a ciò che vede e a ciò che ha in mente. Tutto il resto, osservava
Turing, è superfluo.

La macchina immaginata da Turing riproduce questo lavoro, ridotto
all'essenziale. Ha un **nastro** lungo quanto serve, diviso in caselle: ogni
casella contiene un simbolo oppure è bianca, cioè vuota. Sul nastro si muove
una **testina**, che guarda una sola casella alla volta. Ciò che la persona
«ha in mente» diventa lo **stato** della macchina, indicato con una parola.
Infine la macchina segue una tabella di regole, scritte tutte nella stessa
forma: «se sei nello stato *vai* e leggi un 1, scrivi 1, spostati di una
casella a destra e resta nello stato *vai*». Quando per la situazione in cui
si trova non c'è nessuna regola, la macchina si ferma.

Con sei regole di questo tipo la macchina somma uno a un numero scritto in
cifre binarie, cioè con i soli 0 e 1. In binario ogni posizione vale il doppio
di quella alla sua destra: $1011$ vale otto, più zero, più due, più uno, cioè
undici ({numref}`fig-nastro-e-testina`). Il procedimento è quello
dell'addizione in colonna: si parte dall'ultima cifra a destra e, se sommando
uno si ottiene due (in binario $10$), si scrive 0 e si porta uno. La macchina,
che vede una casella alla volta, deve prima andare a cercare l'ultima cifra.

La testina parte dalla prima cifra a sinistra, nello stato *vai*. In questo
stato la macchina riscrive la cifra che legge (uno 0 o un 1) e si sposta a
destra; quando trova la casella bianca, torna indietro di una casella e passa
allo stato *riporto*. Nello stato *riporto* un 1 diventa 0 e la testina si
sposta a sinistra, mentre uno 0, o una casella bianca, diventa 1 e chiude il
riporto. La macchina passa allora allo stato *fine*, per il quale non c'è
nessuna regola, e si ferma. Da $1011$ si arriva a $1100$, dodici.

Il passo decisivo è che le regole di una macchina si possono
scrivere sul nastro, come simboli fra gli altri. Turing costruì quindi una
macchina **universale**, che imita qualunque altra macchina, purché le si dia
la sua descrizione. Le sue regole, poche e fisse, dicono soltanto come leggere
e applicare quelle scritte sul nastro: se vi trova le sei dell'addizione e
$1011$, scrive $1100$. [È l'idea del computer che esegue programmi diversi
senza cambiare un solo filo dei suoi circuiti]{.pt-matita}, e Turing la ebbe
più di dieci anni prima che ne funzionasse uno con il programma scritto in
memoria.

Una macchina così semplice sa calcolare tutto ciò che si può calcolare con un
procedimento? I linguaggi di programmazione di oggi, Python compreso, sanno
fare le stesse cose della macchina, e lo si può dimostrare, perché ciascuno di
essi sa imitare la macchina, e la macchina ciascuno di essi. Che nessun
procedimento sfugga a tutti loro, invece, è una tesi, la **tesi di
Church-Turing**, e non un teorema: la definizione di Turing è precisa, ma
l'idea di procedimento viene dall'esperienza, e che le due coincidano non si
può dimostrare. Un procedimento che smentisca la tesi non è mai stato trovato.

Un sistema che sa imitare qualunque macchina di Turing si dice
**Turing-completo**, a condizione che gli si dia tutta la memoria che richiede.
Un computer reale ne ha una quantità finita, e davanti a un calcolo che ne
richiede di più si ferma, mentre la macchina di Turing, con il suo nastro senza
fine, andrebbe avanti.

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

La prima macchina d'esempio dell'articolo di Turing ha quattro stati e stampa
la successione $0\,1\,0\,1\ldots$ senza fermarsi mai.

Il risultato decisivo è la **macchina universale** $U$. Codificata ogni
macchina come una stringa $\langle M\rangle$, esiste una macchina $U$ tale che
$U(\langle M\rangle, x)$ si arresta se e solo se $M(x)$ si arresta, e in quel
caso produce la stessa uscita. Così [il programma diventa un dato, ed è questo
lo schema concettuale del calcolatore a programma memorizzato]{.pt-matita}.

La **tesi di Church-Turing** afferma che le funzioni calcolabili da un
procedimento effettivo sono esattamente quelle calcolabili da una macchina di
Turing, o, in modo equivalente, quelle $\lambda$-definibili (Church) o
ricorsive generali (Gödel, Herbrand, Kleene). La tesi non è un teorema, perché
uno dei due lati, la nozione di procedimento effettivo, è informale; a suo
favore stanno tuttavia le equivalenze dimostrate fra tutti i formalismi
proposti.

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
lo spostamento (`+1` a destra, `-1` a sinistra, `0` fermo) e lo stato nuovo. La
funzione `esegui` applica le regole finché ne trova una adatta alla situazione.
Dopo la macchina che somma uno, il programma esegue la prima macchina
dell'articolo di Turing.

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
scrivere per sempre, e lo si capisce dalle sue quattro regole. Ciascuna sposta
la testina a destra e passa allo stato successivo; dall'ultimo si torna al
primo. Poiché parte da un nastro vuoto e va sempre a destra, la testina trova
soltanto caselle bianche, e per la casella bianca ogni stato ha la sua regola.

## La domanda che nessun programma risolve

L'algoritmo di Euclide si ferma sempre, e lo si può dimostrare: ogni resto è
più piccolo di quello precedente, che gli fa da divisore, e sotto lo zero non
può scendere. Il **problema della fermata** (*halting problem*) pone la stessa
domanda in generale: chiede se esista un procedimento che, data una qualunque
macchina e il suo ingresso, cioè i dati da cui parte, dica sempre se quella
macchina si fermerà.

`````{tab} Elementare

Supponiamo che qualcuno sostenga di aver scritto il Profeta, un programma che
risponde a questa domanda. Gli si dà un programma qualunque, insieme al suo
ingresso, e il Profeta risponde «si ferma» oppure «gira per sempre», senza
sbagliare mai.

Un programma, come si è visto con la macchina universale, si può passare a un
altro programma come un dato. Si può quindi scriverne uno, il Dispetto,
costruito per smentire il Profeta.

Il Dispetto riceve la descrizione di un programma, cioè il testo delle sue
regole, e chiede al Profeta che cosa farebbe quel programma se ricevesse come
ingresso quel testo. Poi fa il contrario: se il Profeta dice «si ferma», il
Dispetto entra in un ciclo senza fine; se dice «gira per sempre», il Dispetto
si ferma subito. Un programma che conta righe, ad esempio, conta anche le
proprie e si ferma: il Profeta lo prevede, e il Dispetto gira per sempre.

Ora si dia al Dispetto, come ingresso, la sua stessa descrizione
({numref}`fig-profeta-e-dispetto`). La domanda che il Dispetto rivolge al
Profeta riguarda allora il Dispetto stesso, con quello stesso ingresso. Se il
Profeta risponde «si ferma», il Dispetto gira per sempre; se risponde «gira per
sempre», il Dispetto si ferma. In entrambi i casi il Profeta sbaglia.

```{figure} ../figures/profeta-e-dispetto.svg
:name: fig-profeta-e-dispetto
:alt: "Un riquadro, il Dispetto, contiene un riquadro più piccolo, il Profeta. Dall'alto entra il testo del Dispetto e arriva al Profeta con la domanda «si ferma?». Dal Profeta escono due frecce. A sinistra la risposta è «si ferma», e il Dispetto gira per sempre; a destra è «gira per sempre», e il Dispetto si ferma. Sotto entrambe è scritto che il Profeta ha sbagliato."
:width: 85%

Il Dispetto riceve il proprio testo e interroga il Profeta su sé stesso.
Qualunque risposta riceva, fa il contrario, e la smentisce.
```

La costruzione funziona con qualunque Profeta, perché a ciascuno si può opporre
il suo Dispetto. Quindi [un Profeta che non sbaglia mai non può
esistere]{.pt-matita}.

Questo risultato risponde anche alla domanda di Hilbert. Le regole di una
macchina e il suo ingresso si possono scrivere come assiomi, ad esempio «se
nello stato *vai* la testina legge 1, al passo dopo è una casella più a
destra». Da questi, un passo alla volta, si ricava «la macchina si ferma»
quando la macchina si ferma davvero, e solo allora. Chi sapesse decidere se
un'affermazione segue dagli assiomi farebbe quindi il lavoro del Profeta, che
non esiste.

Non ne segue che non si sappia mai se un programma si ferma. Metà della
domanda, anzi, è facile: se si ferma, basta lasciarlo girare e prima o poi lo
si vede. La difficoltà sta nell'altra metà, perché «non si è ancora fermato»
non vuol dire «non si fermerà mai». Per alcuni programmi, come l'algoritmo di
Euclide, la risposta si ottiene con una dimostrazione.

Ci sono però procedimenti di poche righe di cui nessuno sa dire se si
fermino partendo da qualunque numero. Uno è quello di Collatz: prende un
numero intero maggiore di zero; se è pari lo dimezza, se è dispari lo triplica
e aggiunge uno, e ripete finché arriva a 1. Partendo da $27$ servono $111$
passi, e il numero sale fino a $9232$ prima di scendere. Nessuno ha trovato un
numero da cui non si arrivi a 1, ma nessuno ha dimostrato che un numero così
non esista.

Si prenda la domanda «questo programma dirà mai una parolaccia?», e si supponga
che un controllore sappia rispondere per tutti. A un programma qualunque si può
impedire di parlare, perché non dica parolacce prima di fermarsi, e fargliene
dire una quando si ferma: la dirà se si ferma, e solo allora. Il controllore
farebbe quindi il lavoro del Profeta, e perciò non esiste.

Lo stesso vale per qualunque domanda sui risultati di un programma, se la
risposta cambia da un programma all'altro: è il **teorema di Rice**. Se la
risposta è uguale per tutti, come per «scrive soltanto con i caratteri della
sua macchina?», non serve nessun controllore. Restano fuori le domande su come
il programma è scritto («quante righe ha?») e quelle con un tempo fissato («si
ferma entro mille passi?»), a cui si risponde facendolo girare.

`````

`````{tab} Superiore

Un insieme è **decidibile** se esiste una macchina che, su ogni ingresso, si
arresta e dice se vi appartiene. Sia

$$
\mathrm{HALT}=\{\langle M,x\rangle : M \text{ si arresta su } x\}.
$$

**Teorema** (Turing, 1936, nella forma moderna):
[$\mathrm{HALT}$ non è decidibile]{.pt-matita}. Infatti, se una macchina $H$
decidesse $\mathrm{HALT}$, si potrebbe costruire la macchina $D$ che, su
ingresso $\langle M\rangle$, esegue $H(\langle M,\langle M\rangle\rangle)$ e
poi entra in un ciclo infinito se la risposta è «si arresta», mentre si arresta
altrimenti. Eseguita su $\langle D\rangle$, questa macchina darebbe la
contraddizione

$$
D(\langle D\rangle)\downarrow \iff D(\langle D\rangle)\uparrow,
$$

dove
$\downarrow$ sta per «si arresta» e $\uparrow$ per «non si arresta». È
l'argomento diagonale di Cantor: le macchine si possono enumerare, e $D$
differisce dalla $n$-esima sul suo stesso indice. $\mathrm{HALT}$ è però
**semidecidibile** (ricorsivamente enumerabile): basta eseguire $M$ su $x$ e
rispondere quando si arresta. Il complemento non lo è: se lo fosse, eseguendo
in parallelo le due procedure si deciderebbe $\mathrm{HALT}$.

Turing formulò il risultato in altri termini. Chiama *circolare* una macchina
che stampa soltanto un numero finito di cifre, che si arresti o no, e dimostra
che nessuna macchina sa decidere, data una descrizione, se sia quella di una
macchina non circolare.

Dall'insolubilità della fermata segue la risposta negativa
all’*Entscheidungsproblem*: dati $M$ e $x$, si costruisce una formula del primo
ordine che è valida se e solo se $M$ si arresta su $x$, quindi un procedimento
che decidesse la validità delle formule deciderebbe anche $\mathrm{HALT}$.

Il **teorema di Rice** {cite}`rice1953classes` generalizza il risultato: ogni
proprietà semantica (della funzione calcolata, non del testo) non banale (non
sempre vera né sempre falsa) è indecidibile. Chi decidesse la proprietà,
infatti, deciderebbe $\mathrm{HALT}$: basta costruire un programma che esegue
$M$ su $x$ e poi calcola una funzione con quella proprietà. Se la funzione mai
definita non ce l'ha (altrimenti si passa alla proprietà negata), il programma
ce l'ha se e solo se $M$ si arresta su $x$.

Nemmeno la {doc}`complessità di Kolmogorov
</AutoSupervisione/capire-e-accorciare>`, cioè la lunghezza del programma più
corto che produce una data stringa, è calcolabile. Se lo fosse, un programma
potrebbe cercare e produrre la prima stringa di complessità maggiore di $n$.
Per scriverlo basta un numero di bit dell'ordine di $\log_2 n$, meno di $n$
quando $n$ è grande: la stringa avrebbe un programma più corto della sua
complessità.

La congettura di Collatz, ancora aperta, mostra che l'arresto è una domanda
difficile anche per programmi minuscoli. Secondo la congettura, l'iterazione
$n\mapsto n/2$ per $n$ pari, $n\mapsto 3n+1$ per $n$ dispari, raggiunge $1$
partendo da ogni intero positivo. Al computer è stata verificata per tutti gli
interi fino ad almeno $2^{68}$ {cite}`barina2021convergence`.

`````

Il calcolo di Collatz, scritto in Python, conta i passi necessari per alcuni
numeri di partenza e cerca, sotto diecimila, quello che ne richiede di più. Per
quanti numeri si provino, però, non si ottiene una dimostrazione.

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

## Una frase che parla di sé

Il risultato annunciato da Gödel a Königsberg riguarda i **sistemi formali**.
Un sistema formale è composto da un elenco di affermazioni di partenza, gli
assiomi, e da regole con cui se ne ricavano altre in modo meccanico, i teoremi.
Il gioco MIU di Hofstadter ne è un esempio in miniatura, con un solo assioma,
la sequenza di lettere MI, e quattro regole per ricavarne altre. Il **teorema
di incompletezza** di Gödel {cite}`godel1931formal` afferma che in ogni sistema
formale abbastanza ricco da contenere l'aritmetica, e che non si contraddica,
esiste un'affermazione vera che il sistema non riesce a dimostrare.

`````{tab} Elementare

Douglas Hofstadter, nel libro *Gödel, Escher, Bach*, fa giocare il lettore con
un sistema minuscolo {cite}`hofstadter1979godel`. Ci sono tre lettere, M, I e
U, una stringa di partenza, MI, e quattro regole per produrre stringhe nuove.
Se una stringa finisce con I, le si può aggiungere in fondo una U; ciò che
segue la M si può raddoppiare (da MIU si passa a MIUIU); tre I di fila si
possono sostituire con una U; due U di fila si possono cancellare. Il gioco
chiede se, partendo da MI, si possa arrivare a MU.

Si può giocare per ore senza mai ottenere MU, ma non se ne conclude niente,
perché la mossa giusta potrebbe essere la prossima.

La risposta arriva uscendo dal gioco e guardando le regole dall'esterno: si
conta quante I contiene ogni stringa. MI ne contiene una. La prima e la quarta
regola non cambiano il numero di I; la seconda lo raddoppia, e il doppio di un
numero è multiplo di tre solo se lo era già; la terza ne toglie tre, e togliere
tre non cambia il resto della divisione per tre. Partendo da una I, quindi,
nessuna di queste mosse porta mai a un numero di I multiplo di tre. Poiché MU
ne contiene zero, che è un multiplo di tre, MU non si può raggiungere.

Una proprietà che nessuna regola può far perdere si chiama **invariante**. Nel
gioco MIU l'invariante è che il numero di I non è un multiplo di tre.

Anche Gödel traduce le frasi in numeri, come il conteggio delle I faceva con le
stringhe; il suo sistema, però, parla proprio di numeri, e così può parlare di
sé. Gödel assegna un numero a ogni simbolo della matematica, e li combina in
modo che ogni frase abbia il suo, dal quale si può sempre risalire alla frase.

Se nel gioco MIU si scrive 3 per M, 1 per I e 0 per U, MI ha il numero 31 e MIU
il numero 310: aggiungere in fondo una U vuol dire moltiplicare per dieci. Allo
stesso modo «questa frase si ricava da quella» diventa una relazione fra due
numeri, che l'aritmetica sa scrivere. Gödel costruisce allora una frase che,
letta attraverso questa numerazione, dice «la frase numero tale non si può
dimostrare», e quel numero è proprio il suo: la frase dice di sé stessa che non
si può dimostrare. Mostrare che una frase così esiste è la parte tecnica del
lavoro di Gödel.

La frase di Gödel è il paradosso del mentitore («questa frase è falsa», falsa
se è vera e vera se è falsa) con una parola cambiata: «falsa» diventa «non
dimostrabile», e al posto della contraddizione si ottiene un risultato.
Supponiamo che la frase abbia una dimostrazione. Il sistema può controllarla
passo per passo, perché questo è ormai un calcolo fra numeri, e quindi dimostra
non soltanto la frase, ma anche che la sua dimostrazione esiste. La frase,
però, dice che non esiste, e il sistema si contraddirebbe. Quindi [se il
sistema non si contraddice, la frase non si può dimostrare; e poiché dice
proprio questo, la frase è vera]{.pt-matita}.

Aggiungere quella frase agli assiomi non risolve il problema, perché il sistema
nuovo ha una frase nuova che non sa dimostrare. Hofstadter chiama
**strano anello** (*strange loop*) questo tornare su sé stessi: dalle frasi sui
numeri si sale a quelle che parlano di frasi, e ci si ritrova al punto di
partenza, fra le frasi sui numeri.

Gödel dimostrò anche un secondo risultato: un sistema abbastanza ricco, se non
si contraddice, non riesce a dimostrare di non contraddirsi. Il sistema,
infatti, sa dimostrare «se non mi contraddico, la frase non è dimostrabile», e
la seconda parte è proprio ciò che la frase dice. Se dimostrasse di non
contraddirsi, dimostrerebbe quindi anche la frase, e non può. La garanzia della
sua coerenza deve venire dall'esterno.

`````

`````{tab} Superiore

Sia $T$ una teoria del primo ordine, con un insieme decidibile di assiomi, che
interpreti l'aritmetica di Robinson (successore, somma e prodotto). La
**numerazione di Gödel** associa a ogni simbolo $s$ un intero positivo $\#s$ e
a ogni sequenza di simboli $s_1\dots s_k$ il numero
$\prod_{i=1}^{k} p_i^{\,\#s_i}$, dove $p_i$ è l’$i$-esimo numero primo. Poiché
la fattorizzazione in numeri primi è unica, la codifica è invertibile; una
dimostrazione, che è una sequenza di formule, si codifica allo stesso modo.

Il predicato «$y$ è il codice di una dimostrazione della formula di codice $x$»
è allora rappresentabile in $T$ da una formula $\mathrm{Prf}_T(y,x)$, cioè $T$
ne dimostra ogni caso vero e ne refuta ogni caso falso. Si pone
$\mathrm{Prov}_T(x)\equiv\exists y\,\mathrm{Prf}_T(y,x)$. Il **lemma di
diagonalizzazione** garantisce che per ogni formula $\varphi(x)$ esista un
enunciato $G$ tale che

$$
T\vdash G\leftrightarrow\varphi(\ulcorner G\urcorner),
$$

dove $\vdash$ si legge «dimostra» e $\ulcorner G\urcorner$ è il codice di $G$.
In particolare, con $\varphi(x)=\neg\mathrm{Prov}_T(x)$ si ottiene l'enunciato
di Gödel, che afferma la propria indimostrabilità.

**Primo teorema di incompletezza.** Se $T$ è coerente, $T\nvdash G$, e $G$ è
quindi vero e non dimostrabile; se $T$ è $\omega$-coerente (non dimostra
$\exists y\,\psi(y)$ quando dimostra $\neg\psi(n)$ per ogni numero $n$), anche
$T\nvdash\neg G$. Infatti, da $T\vdash G$ seguirebbe
$T\vdash\mathrm{Prov}_T(\ulcorner G\urcorner)$, e quindi $T\vdash\neg G$,
contro la coerenza. Dimostrando $\neg G$, invece, $T$ affermerebbe che una
dimostrazione di $G$ esiste e insieme ne refuterebbe ogni candidato, contro la
$\omega$-coerenza. L'ipotesi di $\omega$-coerenza è di Gödel; Rosser (1936),
con un enunciato modificato, la ridusse alla sola coerenza.

**Secondo teorema.** Se $T$ è coerente, non dimostra l'enunciato
$\mathrm{Con}_T$ che formalizza la propria coerenza, purché $\mathrm{Prov}_T$
sia costruito nel modo naturale, cioè soddisfi le condizioni di derivabilità di
Hilbert, Bernays e Löb. Sotto queste condizioni, infatti,
$T\vdash\mathrm{Con}_T\to G$, e $G$ non è dimostrabile.

Gödel, nell'introduzione dell'articolo, nota l'analogia con le antinomie di
Richard e del mentitore. La differenza è che «vero» non è definibile
nell'aritmetica (Tarski), mentre «dimostrabile» lo è, e per questo l'antinomia
diventa un teorema.

L'incompletezza, nella forma «esiste un enunciato vero che $T$ non dimostra»,
segue anche dall'insolubilità della fermata, e per questa via basta l'ipotesi
di coerenza. Se ogni enunciato vero della forma «$M$ non si arresta su $x$»
fosse dimostrabile in $T$, infatti, si potrebbe decidere $\mathrm{HALT}$
simulando $M$ su $x$ e, in parallelo, enumerando le dimostrazioni di $T$ in
cerca di quella negazione. Se $M$ si arresta lo rivela la simulazione; se non
si arresta, prima o poi arriva la dimostrazione. La risposta, poi, sarebbe
giusta: quando $M$ si arresta, l'enunciato che lo afferma è vero e $\Sigma_1$
(dice che esiste un certo calcolo finito), quindi dimostrabile nell'aritmetica
di Robinson e in $T$, e una $T$ coerente non ne dimostra anche la negazione.
Poiché $\mathrm{HALT}$ non è decidibile, qualche enunciato vero di quella forma
resta indimostrabile.

Il sistema MIU illustra in piccolo il ragionamento metamatematico: la domanda
«MU è un teorema?» non si risolve derivando, ma con un invariante del sistema,
il numero di I modulo $3$, che nell'assioma vale $1$. La regola che raddoppia
manda $1\mapsto 2$ e $2\mapsto 1$, e le altre lo conservano. Il resto è quindi
diverso da zero in ogni teorema, e MU, in cui vale zero, non è un teorema.

`````

Un programma può giocare al MIU per enumerazione: genera tutte le stringhe che
le regole raggiungono partendo da MI, senza mai superare dodici lettere, e per
ciascuna calcola il resto del numero di I diviso per tre.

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
IV, potrebbe ancora arrivare a MU. A chiudere la questione è l'invariante: fra
i resti stampati lo zero non c'è, e il ragionamento sulle regole spiega perché
non può comparire per nessuna stringa.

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

Il punto debole sta nelle parole «vediamo che è vera». La frase di Gödel è vera
solo se il sistema non si contraddice mai. Nella logica, infatti, da una
contraddizione segue ogni affermazione: se valgono A e non A, da A segue «A
oppure B» per qualunque B, e poiché A è falsa resta B. Un sistema che si
contraddice dimostra anche la frase di Gödel, che è quindi falsa, perché dice
di non potersi dimostrare. Per «vedere» che la frase è vera, quindi, [bisogna
sapere che il sistema è senza contraddizioni]{.pt-matita}.

Per il secondo risultato di Gödel, però, un sistema abbastanza ricco, se non si
contraddice, non riesce a dimostrarlo di sé stesso. Se la mente fosse un
sistema di regole complicato come un cervello, nemmeno lei saprebbe dimostrare
di non contraddirsi mai; e chi conosce un po’ le persone ha buone ragioni per
dubitarne. L'argomento di Lucas dà quindi per scontato ciò che dovrebbe
dimostrare.

Turing aveva già risposto a un argomento di questo tipo nel 1950. Che ogni
singola macchina abbia dei limiti è dimostrato; che la mente umana non ne abbia
è stato soltanto affermato. Inoltre, chi trova la domanda che mette in
difficoltà una macchina non ha battuto tutte le macchine: un'altra può
rispondere, e trovarsi in difficoltà su una domanda diversa.

`````

`````{tab} Superiore

Secondo Lucas, se una mente $\mathcal{M}$ fosse una macchina, sarebbe descritta
da un sistema formale $T_{\mathcal{M}}$; la mente riconosce come vero
$G_{T_{\mathcal{M}}}$, che $T_{\mathcal{M}}$ non dimostra; dunque la mente
supera ogni macchina. Il passaggio che non regge è il secondo: $G_T$ è vero se
$T$ è coerente, e l'argomento richiede che la mente sappia che
$T_{\mathcal{M}}$ è coerente. Per il secondo teorema, però, se
$T_{\mathcal{M}}$ è coerente non dimostra $\mathrm{Con}_{T_{\mathcal{M}}}$;
l'argomento presuppone quindi che la mente conosca la coerenza di un sistema di
complessità arbitraria che la descrive, cioè presuppone la conclusione.

Questa è l'obiezione di Putnam {cite}`putnam1960minds`, e Benacerraf
{cite}`benacerraf1967god` ne ha dato la forma più discussa: al più, se la mente
è una macchina, non può sapere quale macchina sia.

La replica di Turing sta nell'articolo del 1950 {cite}`turing1950computing`,
fra le obiezioni al gioco dell'imitazione (la terza, quella «matematica»). I
limiti di ogni macchina *particolare* sono dimostrati; che l'intelletto umano
ne sia privo, invece, è stato soltanto affermato. Inoltre, quando una macchina
sbaglia la risposta alla domanda critica, «potrebbero esserci uomini più bravi
di qualunque macchina data, ma potrebbero anche esserci altre macchine più
brave ancora».

In definitiva, i teoremi limitativi affermano che nessun sistema formale
coerente e abbastanza ricco decide tutta l'aritmetica, e che nessun programma
decide, per tutti i programmi, una proprietà semantica non banale; [nulla, in
essi, dimostra una differenza fra menti e macchine]{.pt-matita}.

`````

I risultati sui limiti dei sistemi formali e dei programmi prendono il nome di
**teoremi limitativi**. Insegnano anche un metodo: a volte la risposta si trova
soltanto guardando il sistema dall'esterno, come nel gioco MIU.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Turing ha dato un senso preciso alla parola «algoritmo»: con un algoritmo si
  calcola ciò che sa calcolare una macchina con un nastro, una testina e una
  tabella di regole. Una sola macchina, quella universale, imita tutte le altre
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
- Gödel: $T$ coerente, con un insieme decidibile di assiomi, che interpreti
  l'aritmetica, è incompleta (Rosser: basta la coerenza) e non dimostra
  $\mathrm{Con}_T$. L'argomento di Lucas presuppone che la mente conosca la
  coerenza del sistema che la descrive, che per il secondo teorema quel sistema
  non dimostra da sé: la premessa contiene la conclusione (Putnam, Benacerraf).
```
`````

Questi limiti non dipendono dalla potenza del computer né dalla bravura di chi
programma, perché valgono per ogni procedimento meccanico, compresi i modelli
che imparano. Escludono un verificatore che dica di ogni programma se si
fermerà, non il controllo di un modello fissato su ingressi di lunghezza
limitata: quegli ingressi sono in numero finito, e in linea di principio si
possono provare tutti.

Un modello così si può controllare, ma in generale il costo è alto. Verificare
una proprietà di una rete neurale con {doc}`attivazioni ReLU
</RetiNeurali/funzioni-attivazione>`, ad esempio che cambiando di poco una
fotografia la risposta non cambi, vuol dire cercare un controesempio, e sapere
se esiste è un problema **NP-completo** {cite}`katz2017reluplex`: una volta
trovato si controlla in fretta, ma ogni metodo noto per trovarlo o escluderlo,
nel caso peggiore, ha un costo che cresce in modo esponenziale con la
dimensione della rete. Dentro questi confini resta un territorio vastissimo:
quello delle macchine che si muovono nel mondo e decidono dove mettere le
ruote, di cui si occupa la sezione sulla {doc}`robotica <applicazioni>`.