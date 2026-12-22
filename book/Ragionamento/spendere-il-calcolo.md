---
titolo_ricerca: "Spendere il calcolo: in larghezza, in profondità, ad albero"
descrizione: "Tre modi di spendere lo stesso calcolo dopo la domanda: tante
  soluzioni indipendenti, una soluzione riletta, una ricerca ad albero guidata
  da un verificatore, e perché l’albero che a Go si migliora da solo sui
  token si inceppa."
---
# Spendere il calcolo: in larghezza, in profondità, ad albero

La ricerca ad albero con due reti neurali al fianco ha portato AlphaGo a
battere i migliori giocatori di Go, come racconta la
{doc}`sezione su MCTS e AlphaGo </DeepReinforcementLearning/mcts-alphago>`.
Quando il gruppo di DeepSeek ha provato la stessa idea sui token di un modello
che ragiona, l’ha elencata fra i tentativi non riusciti: con un modello già
addestrato a giudicare le risposte a metà la ricerca aiutava a rispondere, ma
non faceva migliorare il modello un giro dopo l’altro {cite}`guo2025deepseek`.
A Go lo stesso metodo si migliora da solo, sulle frasi si inceppa, e il perché
si vede confrontando tre modi di spendere lo stesso calcolo, uno dei quali è
proprio l’albero.

Un modello che risponde spende calcolo, e il calcolo che spende dopo la domanda
si conta in passaggi generati, dove un passaggio è un pezzo del ragionamento,
come un calcolo intermedio o una riga di una dimostrazione. Una soluzione di
$L$ passaggi $u_1, \dots, u_L$, come nella sezione sui
{doc}`verificatori </Ragionamento/verificatori>`, ne richiede $L$. Il
**budget** $B$ è il numero di passaggi che il modello può scrivere in tutto, e
si può spendere in modi molto diversi: con $B$ pari a $N L$ passaggi si
scrivono $N$ soluzioni intere, oppure una soluzione sola e $N L - L$ passaggi
di revisione, oppure $N$ soluzioni parziali che avanzano insieme. Con soluzioni
di 8 passaggi e $N = 16$, per esempio, il budget è di 128 passaggi. Il budget
non include le letture del verificatore, che legge un testo già scritto tutto
in una volta, senza generarlo token dopo token, e in tempo costa molto meno di
una scrittura: è una semplificazione, e il confronto a parità di budget torna a
dichiararla.

## Lo stesso calcolo, speso in tre modi

I tre modi differiscono per la forma del calcolo, cioè per quali passaggi
dipendono da quali.

- **In larghezza** si scrivono $N$ soluzioni complete, ciascuna indipendente
  dalle altre, e alla fine se ne sceglie una: la sceglie un verificatore, con il
  best-of-N o il voto pesato della sezione sui verificatori, oppure vince la
  risposta finale più frequente, con il voto di maggioranza della
  self-consistency {cite}`wang2023selfconsistency`. I passaggi di una soluzione
  non influenzano quelli di un’altra.
- **In profondità** si scrive una soluzione sola, che il modello continua a
  rileggere e a correggere finché il budget lo permette. Ogni passaggio nuovo
  dipende da tutta la traccia scritta fin lì.
- **Ad albero** si fanno avanzare insieme molte soluzioni parziali, e a ogni
  passaggio un verificatore decide quali tenere e quali abbandonare: è una beam
  search sui passaggi, della stessa famiglia di quella con cui la {doc}`sezione
  sulla traduzione </NaturalLanguageProcessing/seq2seq-traduzione>` sceglie le
  parole, con una differenza: qui a decidere è un verificatore e non la
  probabilità che il modello assegna al testo.

La sezione sul {doc}`post-addestramento </Transformers/post-training>` ha già
distinto tre modi di migliorare una risposta (le istruzioni, le preferenze, il
calcolo speso mentre si risponde). Qui si resta dentro il terzo, e lo si taglia
secondo la forma del calcolo. È un taglio vicino a quello fra calcolo parallelo
e calcolo sequenziale che usano Snell e colleghi e Muennighoff e colleghi
{cite}`snell2024scaling,muennighoff2025s1`: la larghezza è parallela, la
profondità è sequenziale, e l’albero le mescola, perché i cammini avanzano in
parallelo e ogni scelta dipende da ciò che i cammini hanno già scritto.

```{figure} ../figures/tre-modi-di-spendere-il-calcolo.svg
:name: fig-tre-modi-calcolo
:alt: "Tre disegni affiancati, ciascuno con 24 passaggi scritti: un punto per passaggio, tranne al centro, dove 4 dei 24 sono rombi. A sinistra, in larghezza: 4 file orizzontali di 6 punti, una per soluzione, indipendenti. La prima è tutta in verde scuro e racchiusa in un contorno ocra, la soluzione scelta; le altre tre hanno un punto in terracotta, il primo errore, seguito da punti bianchi con il bordo terracotta, scritti sopra l’errore. Sotto, la scritta dice che 8 passaggi su 24 stanno sopra un errore. Al centro, in profondità: una prima fila di sei punti con un errore al terzo, e quattro file più corte che ripartono da un passaggio più avanti, collegate con linee tratteggiate alla fila da cui riprendono; l’ultima fila è tutta in verde scuro. A destra della quinta fila stanno 4 rombi ocra, le riletture senza dubbi. A destra, ad albero: 6 colonne di 4 punti, e in ogni colonna tranne l’ultima due punti sono barrati e grigi, i cammini scartati, mentre due restano in verde scuro e si ramificano ciascuno in due. Il verificatore del disegno non sbaglia mai, e per questo la scritta in basso dice che 0 passaggi su 24 stanno sopra un errore. Un cerchio ocra segna il cammino scelto nell’ultima colonna."
:width: 100%

Lo stesso budget di 24 passaggi, un segno per passaggio, speso in tre modi. In
larghezza 8 passaggi sono scritti sopra un errore già commesso. In profondità i
punti di una fila sono quelli che si riscrivono da un passaggio sospetto in
poi, e i rombi sono le riletture senza dubbi. Ad albero, con un verificatore
che nel disegno non sbaglia mai, un cammino sbagliato smette di crescere appena
viene scartato, e nessun passaggio è scritto sopra un errore.
```

{numref}`fig-tre-modi-calcolo` mette i tre modi sullo stesso budget: in ciascun
disegno si scrivono 24 passaggi, e cambia che cosa si fa di quelli già scritti.
Ciascuno dei tre si studia con lo stesso modello giocattolo della sezione sui
verificatori: una soluzione di $L$ passaggi, ciascuno giusto con probabilità
$\rho$ (la lettera greca *rho*), e giusta nel complesso soltanto se lo sono
tutti.

## In larghezza: tanti tentativi indipendenti

Con un tentativo solo, una soluzione di $L$ passaggi è giusta con probabilità
$p = \rho^L$, perché lo devono essere tutti i passaggi. Con $N$ tentativi
indipendenti, e un verificatore che riconosca quello giusto, la probabilità che
il problema sia risolto è quella del pass@$N$ della sezione sui verificatori, e
il costo è $N L$ passaggi. Quanto il verificatore sbagli nello scegliere l’ha
già misurato quella sezione; qui conta un’altra domanda, cioè quanta parte del
calcolo speso lavora davvero.

`````{tab} Elementare

Un cruciverba ha otto parole da inserire, una dopo l’altra. Ciascuna è giusta
quattro volte su cinque, indipendentemente dalle altre, e la griglia è giusta
soltanto se lo sono tutte e otto: otto fattori 0,8 moltiplicati fra loro fanno
0,168, circa una griglia su sei. Per non affidarti a un foglio solo ne prepari
otto copie e le compili tutte, ciascuna da cima a fondo, con la penna e senza
guardare le altre. Un foglio è sbagliato più di otto volte su dieci, ma che lo
siano tutti e otto insieme capita meno di una volta su quattro: la probabilità
che almeno uno sia giusto sale a 0,770. Intanto hai scritto 64 parole, e un
amico che non sa risolvere cruciverba deve ancora guardare gli otto fogli e
dire quale gli sembra in ordine: per giudicare gli basta vedere se le parole
stanno bene insieme, ed è più facile che trovarle.

Sui fogli sbagliati lo spreco è maggiore di quanto sembri. Se la terza parola è
sbagliata, le cinque successive le scrivi sopra un errore già fatto: anche se
sono giuste, il foglio è perso, e con la penna non te ne accorgi e lo finisci
comunque. In media, con parole giuste quattro volte su cinque, il 48,0% di
quelle che scrivi sta sopra una parola sbagliata. [Ogni copia in più ti dà
un’altra occasione di non sbagliare, e costa altre otto parole, comprese quelle
scritte sopra un errore]{.pt-matita}.

Più il cruciverba è difficile, più copie servono. Con parole giuste sette volte
su dieci la griglia riesce una volta su diciassette (0,058), e per essere
sicuri al 90% di averne una giusta bisogna compilare 39 fogli, cioè 312 parole.

`````

`````{tab} Superiore

Con $\rho$ la probabilità che un passaggio sia giusto, e passaggi indipendenti,
una soluzione intera è giusta con probabilità $p = \rho^L$. Con $N$ soluzioni
indipendenti e un verificatore esatto la copertura è

$$
\mathrm{pass@}N = 1 - (1 - p)^N ,
$$

e, se tutti i problemi hanno la stessa $p$, per coprirne una quota $c$ servono
$N \ge \ln(1 - c)/\ln(1 - p)$ soluzioni, cioè circa $\ln\!\big(1/(1-c)\big)/p$
quando $p$ è piccolo. Con difficoltà diverse da un problema all’altro la
copertura è la media $\mathbb{E}\big[1 - (1 - p)^N\big]$ sui problemi. Il costo
cresce come $1/p$: ogni passaggio che il modello sbaglia più spesso moltiplica
il numero di soluzioni necessarie, e il budget con esso, $B = N L$.

Il passaggio $j$ è scritto sopra un prefisso già sbagliato con probabilità
$1 - \rho^{j-1}$, perché il prefisso è giusto soltanto se lo sono i $j - 1$
passaggi che lo precedono. La quota di passaggi scritti in questo modo è

$$
1 - \frac{1}{L}\sum_{j=1}^{L}\rho^{\,j-1} = 1 - \frac{1 - \rho^{L}}{L\,(1 - \rho)} ,
$$

e non dipende da $N$: soluzioni indipendenti non condividono niente, quindi
ciascuna paga per intero i passaggi che seguono il proprio primo errore. È lo
spreco strutturale della larghezza, e nessun verificatore lo riduce, perché
agisce soltanto a soluzione finita.

`````

Il programma calcola le due grandezze, il numero di soluzioni che serve a
coprire il 90% dei problemi e la quota di passaggi scritti sopra un errore, per
tre livelli di difficoltà, che qui sono tre valori di $\rho$.

```python
import math

L = 8                                   # passaggi di una soluzione
COPERTURA = 0.9                         # quota di problemi che si vuole coprire

for nome, rho in (("facile", 0.9), ("medio", 0.8), ("difficile", 0.7)):
    p = rho ** L                                         # tutti i passaggi giusti
    N = math.ceil(math.log(1 - COPERTURA) / math.log(1 - p))
    utili = sum(rho ** (j - 1) for j in range(1, L + 1))  # passaggi scritti su un prefisso ancora giusto
    print(f"{nome:9s} rho={rho}: soluzione giusta {p:.3f}; per coprire il {COPERTURA:.0%} servono "
          f"N={N} soluzioni, cioe' {N * L} passaggi; scritti sopra un errore: {1 - utili / L:.1%}")

p = 0.8 ** L
print(f"otto soluzioni a rho=0.8: almeno una giusta {1 - (1 - p) ** 8:.3f}, passaggi scritti {8 * L}")
```

```text
facile    rho=0.9: soluzione giusta 0.430; per coprire il 90% servono N=5 soluzioni, cioe' 40 passaggi; scritti sopra un errore: 28.8%
medio     rho=0.8: soluzione giusta 0.168; per coprire il 90% servono N=13 soluzioni, cioe' 104 passaggi; scritti sopra un errore: 48.0%
difficile rho=0.7: soluzione giusta 0.058; per coprire il 90% servono N=39 soluzioni, cioe' 312 passaggi; scritti sopra un errore: 60.7%
otto soluzioni a rho=0.8: almeno una giusta 0.770, passaggi scritti 64
```

Passando dal livello facile a quello difficile il numero di soluzioni da
scrivere sale da 5 a 39, quasi otto volte tanto, e la quota di passaggi scritti
sopra un errore sale dal 28,8% al 60,7%: quanto più il problema è difficile,
tanto più la larghezza spreca. I due modi che seguono nascono da qui. La
profondità butta via meno, perché rilegge la soluzione che ha; l’albero butta
via meno ancora, perché interrompe una soluzione appena il verificatore la
giudica sbagliata.

## In profondità: la stessa soluzione, riletta

In profondità il modello non scrive soluzioni nuove: prolunga la sua. Dopo aver
scritto, prova a fermarsi, e chi governa il budget, cioè il programma che
esegue il modello, può impedirglielo. Muennighoff e colleghi lo chiamano
**budget forcing** {cite}`muennighoff2025s1`, e lo applicano a un modello che
scrive il ragionamento fra due delimitatori speciali, due token che ne segnano
l’inizio e la fine, prima della risposta. Per imporre un massimo, quando il
budget è finito si aggiunge in coda il delimitatore che chiude il ragionamento,
e il modello passa a rispondere con ciò che ha. Per imporre un minimo, quando
il modello prova a chiudere si sopprime il delimitatore e si aggiunge in coda
la parola *Wait* («aspetta»), che lo induce a rileggere la traccia:
nell’esempio degli autori il modello conta due «r» in *raspberry*, riceve
l’«aspetta», riconta le lettere una a una e corregge la risposta in tre. Il
metodo non richiede un verificatore: il giudice della rilettura è il modello
stesso.

`````{tab} Elementare

Compili il cruciverba una volta sola, con la penna, e poi lo rileggi da capo
con un bianchetto in mano. Per ogni parola ti chiedi se ti convince. Una parola
sbagliata ti insospettisce una volta su due, perché è facile accorgersene a
metà; una giusta ti insospettisce due volte su cento, perché ogni tanto
un’ombra di dubbio viene anche lì. Al primo dubbio cancelli quella parola e
tutte le successive, riprendi a scrivere da lì e poi ricominci a rileggere da
capo: il costo di una rilettura è il numero di parole riscritte. Quando arrivi
in fondo senza dubbi la rilettura finisce, e il foglio sembra a posto.

Un compilatore troppo sicuro di sé si ferma qui. Chi comanda il tempo può
impedirglielo: alla fine gli dice «aspetta, rileggi ancora», e una rilettura
che finisce senza dubbi costa soltanto quella parola, «aspetta», che conta come
una parola scritta. Se ti fermi alla prima rilettura in cui niente ti
insospettisce, la griglia è giusta nel 44,9% dei casi, contro il 16,8% di
quando non si rilegge. Con quattro riletture in più si arriva all’82,0%, con
otto all’86,2%, con sedici all’86,8%: dopo l’ottava non si guadagna quasi più,
e si scrivono molte più parole, da 41,2 a 61,8. Muennighoff e colleghi vedono
un appiattimento simile nei loro dati, e un modello costretto ad aspettare
troppe volte finisce per ripetersi {cite}`muennighoff2025s1`.

Conta anche come si leggono i dati. Se fra tanti fogli tieni soltanto quelli
compilati con meno parole, ti sembrano i migliori: i fogli lunghi sono quelli
in cui hai sbagliato e sei tornato indietro, quindi la lunghezza dice quanto il
cruciverba era difficile, e non soltanto quanto lavoro utile hai fatto.
Rileggere, poi, ha un prezzo: una griglia giusta esce intatta da una rilettura
nel 91,15% dei casi, non sempre, perché il dubbio sbagliato fa cancellare
parole buone, e quando si riscrivono possono venire peggio.

Tutto dipende da quanto bene ti accorgi dei tuoi errori. Se una parola
sbagliata ti insospettisce quanto una giusta, due volte su cento, rileggere non
cambia niente: la griglia riesce nel 17,2% dei casi, cioè come prima, a meno
delle oscillazioni del caso. Se non ti insospettisce mai, la riuscita scende al
14,2%, perché i dubbi sulle parole giuste le rovinano senza nessuna correzione
in cambio. [Rileggersi aiuta quanto sai riconoscere i tuoi errori]{.pt-matita},
e chi non li vede non li corregge, per quante volte lo costringano a
ricominciare.

`````

`````{tab} Superiore

Una rilettura scorre i passaggi da sinistra a destra. Il passaggio $j$ solleva
un dubbio con probabilità $\eta$ se è sbagliato e $\omega$ se è giusto, in modo
indipendente dagli altri (questa $\omega$ è una probabilità, la frequenza dei
falsi allarmi, e non i parametri del verificatore della sezione sui
verificatori). Detto $j^\star$ il primo passaggio sospetto, il modello riscrive
i passaggi $j^\star, \dots, L$, ciascuno giusto con probabilità $\rho$ come
nella scrittura iniziale, e la rilettura costa $L - j^\star + 1$ passaggi.
Riscrivere tutto il suffisso, anche i passaggi giusti dopo $j^\star$, è una
scelta del modello giocattolo, che imita un modello che riprende il
ragionamento dal punto in cui dubita: con passaggi indipendenti, in sé, non
sarebbe necessario.

Se nessun passaggio solleva un dubbio il costo è 1, la parola che il budget
forcing aggiunge in coda. È un’ipotesi favorevole alla profondità: nel modello
s1 di Muennighoff e colleghi ogni *Wait* fa generare altri token di
ragionamento, e una rilettura senza dubbi costa più di quella sola parola. La
soluzione si chiude dopo $t + 1$ riletture senza dubbi, cioè dopo $t$
estensioni imposte oltre a quella con cui il modello si sarebbe fermato da
solo.

Una soluzione giusta resta tale dopo una rilettura se non sorge nessun dubbio,
oppure se il primo dubbio cade in $j$ e il suffisso riscritto riesce:

$$
\Pr[\text{resta giusta}] = (1 - \omega)^{L}
+ \sum_{j=1}^{L} (1 - \omega)^{j-1}\,\omega\,\rho^{\,L-j+1} ,
$$

che per $L = 8$, $\omega = 0{,}02$, $\rho = 0{,}8$ vale 0,9115, e la simulazione
lo conferma. Il termine che pesa è il primo: ciascuna rilettura espone
una soluzione giusta a un falso allarme con probabilità $1 - (1-\omega)^{L}$, e
l’accuratezza non tende a 1 al crescere di $t$. A $\eta$ fissato tende a un
valore stazionario che dipende da $L$, $\rho$, $\eta$ e $\omega$ e non dal
budget: con i valori scelti, fra $t = 8$ e $t = 16$ l’accuratezza si muove di
meno di un punto. Nei dati sperimentali di Muennighoff e colleghi l’accuratezza
cresce con il numero di volte che si impedisce al modello di fermarsi e poi si
appiattisce, un andamento simile, che gli autori però attribuiscono ad altro:
sopprimere il delimitatore troppe volte spinge il modello a ripetersi in cicli,
e la finestra di contesto pone un limite alla lunghezza della traccia
{cite}`muennighoff2025s1`.

Il dubbio porta informazione soltanto se $\eta > \omega$. Con $\eta = \omega$
la posizione $j^\star$ è indipendente dai valori dei passaggi, e riscrivere un
suffisso scelto in quel modo lascia invariata la distribuzione della soluzione:
l’accuratezza resta $\rho^{L}$. Con $\eta < \omega$ peggiora. Muennighoff e
colleghi osservano anche che, se si campiona finché la traccia non sta sotto un
limite di lunghezza, l’accuratezza scende al crescere del limite, e avanzano
l’ipotesi che le tracce lunghe siano quelle in cui il modello ha sbagliato ed è
tornato sui propri passi: la lunghezza della traccia misura anche la
difficoltà, e non soltanto lo sforzo utile.

`````

Il programma simula la rilettura con i parametri della formula, controlla la
probabilità che una soluzione giusta resti tale, e conta accuratezza e passaggi
scritti al crescere delle estensioni.

```python
import random

random.seed(7)
L = 8                    # passaggi di una soluzione
PASSO_OK = 0.8           # probabilita' che un passaggio sia giusto
ETA = 0.5                # probabilita' di dubitare di un passaggio sbagliato
OMEGA = 0.02             # probabilita' di dubitare di un passaggio giusto (falso allarme)


def rileggi(giusti, eta):
    """Una rilettura da sinistra a destra: al primo dubbio si riscrive da quel passaggio in avanti.
    Restituisce (passaggi scritti, dubbio trovato); senza dubbi la parola «Wait» costa un passaggio."""
    for j in range(L):
        if random.random() < (OMEGA if giusti[j] else eta):
            for i in range(j, L):
                giusti[i] = random.random() < PASSO_OK
            return L - j, True
    return 1, False


def prova(estensioni, eta=ETA, prove=20000):
    """Accuratezza e passaggi scritti in media: ci si ferma dopo estensioni + 1 riletture senza dubbi."""
    giuste = scritti = 0
    for _ in range(prove):
        giusti = [random.random() < PASSO_OK for _ in range(L)]
        scritti += L
        tranquille = 0
        while tranquille <= estensioni:
            costo, dubbio = rileggi(giusti, eta)
            scritti += costo
            tranquille += not dubbio
        giuste += all(giusti)
    return giuste / prove, scritti / prove


# Una soluzione giusta resta giusta dopo una rilettura? Formula contro simulazione.
resta = (1 - OMEGA) ** L + sum((1 - OMEGA) ** (j - 1) * OMEGA * PASSO_OK ** (L - j + 1)
                               for j in range(1, L + 1))
n = 200_000
visti = 0
for _ in range(n):
    giusti = [True] * L
    rileggi(giusti, ETA)
    visti += all(giusti)
print(f"giusta che resta giusta dopo una rilettura: formula {resta:.4f}, simulata {visti / n:.4f}")

print(f"nessuna rilettura: accuratezza {PASSO_OK ** L:.3f}, passaggi scritti {L}")
print("estensioni  accuratezza  passaggi scritti")
for t in (0, 1, 2, 4, 8, 16):
    a, c = prova(t)
    print(f"{t:10d}  {a:11.3f}  {c:16.1f}")

print("quando il dubbio non distingue gli errori (4 estensioni):")
for eta in (0.0, 0.02, 0.1, 0.25):
    a, _ = prova(4, eta)
    print(f"  eta = {eta:4.2f}: accuratezza {a:.3f}")
```

```text
giusta che resta giusta dopo una rilettura: formula 0.9115, simulata 0.9114
nessuna rilettura: accuratezza 0.168, passaggi scritti 8
estensioni  accuratezza  passaggi scritti
         0        0.449              15.8
         1        0.620              20.6
         2        0.722              24.0
         4        0.820              30.1
         8        0.862              41.2
        16        0.868              61.8
quando il dubbio non distingue gli errori (4 estensioni):
  eta = 0.00: accuratezza 0.142
  eta = 0.02: accuratezza 0.172
  eta = 0.10: accuratezza 0.282
  eta = 0.25: accuratezza 0.495
```

Le estensioni, in definitiva, valgono finché il modello sa riconoscere un
passaggio sbagliato quando lo rilegge. La rilettura non ha bisogno di un
verificatore esterno, e per questo un verificatore che inganna non la tocca,
ma ha bisogno di un modello che si accorga dei propri errori: come un
modello impari a rileggersi da sé, senza che la parola *Wait* gli venga accodata
da fuori, lo racconta la sezione sul {doc}`rinforzo con ricompense verificabili
</Ragionamento/rinforzo-verificabile>`.

## Ad albero: tenere i passaggi che promettono

Ad albero i cammini, cioè le soluzioni parziali, avanzano insieme, e a ogni
passaggio si tengono quelli che il verificatore preferisce. L’algoritmo di
Snell e colleghi, che applicano una beam search a un verificatore sui passaggi
{cite}`snell2024scaling`, procede così. Si hanno $N$ cammini. A ogni passaggio
il verificatore dà un punteggio $v$ a ciascun prefisso, si tengono i $K = N/b$
migliori, e da ciascuno si scrivono $b$ prolungamenti, in modo da tornare a $N$
cammini: con $N = 16$ e $b = 4$ se ne tengono 4, e ciascuno ne genera 4. Ogni
giro scrive $N$ passaggi e i giri sono $L$, quindi il budget è $N L$, lo stesso
della larghezza con $N$ soluzioni. Alla fine Snell e colleghi scelgono fra gli
$N$ cammini finali con il voto pesato della sezione sui verificatori; il
programma, più semplice, tiene quello di punteggio massimo.

Nel gioco del 24, che chiede di combinare quattro numeri con le quattro
operazioni per ottenere 24, il Tree of Thoughts {cite}`yao2023tree` è la stessa
procedura con un valutatore diverso: non un modello addestrato a giudicare i
passaggi, ma il modello stesso che li scrive, interrogato con un prompt
(«sicuro», «forse», «impossibile»). La
{doc}`sezione sul context engineering </Agenti/context-engineering>` ne riporta
i risultati; qui conta che cosa fa il budget.

`````{tab} Elementare

Torna al cruciverba di otto parole, ora a matita e con sedici fogli sul tavolo.
Su ciascuno scrivi la prima parola, ogni volta una diversa, e l’amico che non
sa risolvere cruciverba guarda i fogli *così come sono* e dà un voto a ciascuno.
Tieni i quattro fogli col voto più alto e getti gli altri dodici; poi ricopi
ognuno dei quattro su quattro fogli, e su ogni foglio scrivi la seconda parola,
sempre in modo diverso. Voto, quattro fogli tenuti, quattro copie ciascuno, e
così per otto giri: alla fine l’amico sceglie il foglio più convincente fra i
sedici completi. Hai scritto sedici parole a ogni giro, 128 in tutto, quanto
sedici cruciverba compilati a penna dall’inizio alla fine. Se invece di gettare
i fogli peggiori li tenessi tutti, senza ricopiarne nessuno, torneresti ai
sedici cruciverba a penna.

La differenza sta in che cosa scrivi sopra un errore. Con parole giuste quattro
volte su cinque, nei sedici cruciverba a penna il 48,0% delle parole è scritto
sopra una parola sbagliata; col tavolo e la matita il 7,5%, perché un
foglio che l’amico giudica sbagliato smette di crescere. Non zero, perché
l’amico è onesto ma non infallibile, e ogni tanto preferisce un foglio
sbagliato a uno giusto. A parità di parole scritte la griglia giusta esce con
probabilità 0,942 invece di 0,491. [Sbagliare costa una parola invece di
otto]{.pt-matita}.

Resta il caso in cui l’amico si sbaglia, che è il più insidioso: una parola
sbagliata che si incastra bene con quelle già scritte e fa sembrare il foglio
più in ordine di uno giusto. Una parola sbagliata su cento è fatta così. Il
foglio riceve un voto alto, viene tenuto e copiato quattro volte, e i fogli
tenuti diventano figli della stessa parola. Con quattro fogli la griglia giusta
esce con probabilità 0,528, con sedici 0,753; con sessantaquattro scende a
0,408, con duecentocinquantasei a 0,038. Più fogli ci sono sul tavolo, più è
probabile che ce ne sia uno così, e il voto, ripetuto a ogni giro, lo promuove.
Il massimo, fra i numeri di fogli provati, sta nel mezzo: pochi fogli danno
poche occasioni di arrivare alla griglia giusta, troppi ne danno troppe alla
parola che inganna.

`````

`````{tab} Superiore

Sia $u^{(i)}_{\le k}$ l’$i$-esimo prefisso di $k$ passaggi e
$v^{(i)}_k = v(x, u^{(i)}_{\le k})$ il suo punteggio. Al giro $k$ si tengono i
$K$ prefissi di punteggio maggiore, e da ciascuno si campionano $b$
prolungamenti $u \sim \pi_\theta(\cdot \mid x, u_{\le k})$, per tornare a $N = K b$
cammini. Alla fine si sceglie

$$
\hat{y} = u^{(i^\star)}_{\le L},
\qquad
i^\star = \arg\max_{i}\, v^{(i)}_{L} ,
$$

che è la regola semplice del programma; nel lavoro di Snell e colleghi la
scelta finale è il voto pesato sulle risposte. Con $b = 1$, cioè $K = N$,
nessun prefisso viene scartato e la procedura è il best-of-N; con $b = N$ se ne
tiene uno solo, e a ogni passaggio si sceglie fra $N$ proposte. Il costo è $N$
passaggi per giro, $N L$ in tutto, qualunque sia $b$.

Il punteggio è quello della sezione sui verificatori, applicato ai prefissi:
$v = \xi + \mu\,\mathbb{1}[\text{prefisso giusto}] + \delta\,\mathbb{1}[\text{il
prefisso contiene un passaggio che inganna}]$, con $\xi \sim \mathcal{N}(0, 1)$
e $\delta > \mu$. Una quota $\psi$ dei passaggi sbagliati inganna, come le
soluzioni convincenti della sezione sui verificatori, e l’inganno sta nel
prefisso, quindi i $b$ figli di un prefisso che inganna lo ereditano.
Il rumore $\xi$ si estrae di nuovo a ogni giro, indipendente anche per i
prefissi ereditati: un verificatore vero è deterministico, e i punteggi di un
padre e dei suoi figli sono correlati. L’ipotesi favorisce l’albero, che a ogni
giro può correggere un giudizio sbagliato.

Il verificatore agisce $L$ volte invece di una. Se il punteggio non inganna
($\psi = 0$), anche se è rumoroso, scartare un prefisso sbagliato appena lo è
evita di scrivere i passaggi che lo seguirebbero: la quota di passaggi scritti
sopra un errore passa dal 48,0% della larghezza al 7,5%, e non a zero perché il
rumore $\xi$ mette ogni tanto un prefisso sbagliato sopra uno giusto. Se invece
un passaggio che inganna entra fra i $K$ tenuti, il suo punteggio
($\delta > \mu$) ce lo mantiene, e con i suoi figli occupa posti del fascio,
cioè dei prefissi tenuti, per tutti i giri che restano. Il numero medio di
passaggi che ingannano scritti per problema è $N L\,\psi\,(1 - \rho)$: 0,26 con
$N = 16$, 4,10 con $N = 256$.

Al crescere di $N$ agiscono quindi due effetti opposti. Più cammini danno più
probabilità che uno arrivi giusto in fondo, come nel pass@$N$; ma danno anche
più probabilità che un passaggio che inganna entri nel fascio, e ne basta uno
perché tenda a vincere. Il primo effetto prevale finché i passaggi che
ingannano sono rari, il secondo quando diventano più di uno per problema, e
l’accuratezza ha un massimo a $N$ intermedio. È la stessa forma della curva a
gobba di Gao e colleghi della sezione sui verificatori {cite}`gao2023scaling`,
dove però in ascissa sta $\kappa$, la radice della divergenza KL dal modello di
partenza, e non $N$. Qui la pressione di selezione è più forte che
nella larghezza, perché l’ottimizzazione contro il verificatore si ripete a
ogni giro.

`````

Il programma confronta i tre modi a parità di budget. Per la larghezza e
l’albero il budget è $B = N L$, con $N$ da 4 a 256; per la profondità, il cui
costo dipende dal numero di estensioni, si prende il numero più alto di
estensioni il cui costo medio sta nel budget: la profondità rispetta il budget
in media e non su ogni problema, mentre larghezza e albero lo rispettano
esattamente. Il verificatore è quello della sezione sui verificatori, con gli
stessi nomi: `MU` e `SALTO` per quanto alza un prefisso giusto e uno che
inganna, e `QUOTA` per la frazione dei passaggi sbagliati che ingannano. Qui è
una quota dei passaggi e non delle soluzioni, e come là sono assunzioni di chi
scrive: mostrano il meccanismo, non misurano un verificatore vero. Anche i
dubbi della rilettura, `ETA` e `OMEGA`, sono scelti per mostrare un meccanismo.

```python
import numpy as np

rng = np.random.default_rng(0)
L = 8                          # passaggi di una soluzione
P = 10_000                     # problemi simulati per ogni cella
MU, SALTO, QUOTA = 1.0, 3.0, 0.01   # il verificatore alza di MU un prefisso giusto e di SALTO uno sbagliato
                                    # che inganna, e una quota QUOTA dei passaggi sbagliati e' di questo tipo
ETA, OMEGA = 0.5, 0.02         # i dubbi della rilettura, come nella sezione sulla profondita'
ETA_CIECO = 0.1                # un modello che si accorge poco dei propri errori
PUNTI = np.arange(L)[None, :]
ESTENSIONI = (0, 1, 2, 4, 8, 12, 16, 24, 32)


def passi(rho, quota, forma):
    """Passaggi appena scritti: giusti con probabilita' rho; fra gli sbagliati, una quota inganna."""
    giusto = rng.random(forma) < rho
    inganna = ~giusto & (rng.random(forma) < quota)
    return giusto, inganna


def larghezza(rho, quota, N):
    """N soluzioni complete e indipendenti; il verificatore giudica ciascuna una volta, alla fine."""
    giusto, inganna = passi(rho, quota, (P, N, L))
    giusta, inganno = giusto.all(axis=2), inganna.any(axis=2)
    v = rng.standard_normal((P, N)) + MU * giusta + SALTO * inganno
    return giusta[np.arange(P), v.argmax(axis=1)].mean()


def albero(rho, quota, N, b=4):
    """Beam search sui passaggi: N cammini, K = N // b tenuti a ogni passaggio, b figli ciascuno.
    Restituisce l'accuratezza e la quota di passaggi scritti sopra un prefisso gia' sbagliato."""
    K = N // b
    giusto, inganna = passi(rho, quota, (P, N))
    sopra_errore = 0.0
    for t in range(1, L + 1):
        v = rng.standard_normal((P, N)) + MU * giusto + SALTO * inganna
        if t == L:
            return giusto[np.arange(P), v.argmax(axis=1)].mean(), sopra_errore / (N * L)
        tieni = np.argsort(-v, axis=1)[:, :K]
        giusto = np.repeat(np.take_along_axis(giusto, tieni, axis=1), b, axis=1)
        inganna = np.repeat(np.take_along_axis(inganna, tieni, axis=1), b, axis=1)
        sopra_errore += (~giusto).sum(axis=1).mean()          # i b figli nascono su un prefisso sbagliato
        nuovo, nuovo_inganna = passi(rho, quota, (P, N))
        giusto, inganna = giusto & nuovo, inganna | nuovo_inganna


def profondita(rho, estensioni, eta=ETA, calma=1):
    """Una soluzione riletta; ci si ferma dopo estensioni + 1 riletture senza dubbi,
    ciascuna delle quali costa calma passaggi (la parola «Wait», se calma = 1).
    Restituisce l'accuratezza e i passaggi scritti in media. Nessun verificatore esterno."""
    giusti = rng.random((P, L)) < rho
    speso = np.full(P, L)
    calme = np.zeros(P, dtype=int)
    while (calme <= estensioni).any():
        vivo = calme <= estensioni
        dubbio = rng.random((P, L)) < np.where(giusti, OMEGA, eta)
        c_e = dubbio.any(axis=1)
        j = dubbio.argmax(axis=1)                              # primo dubbio
        riscrivi = (vivo & c_e)[:, None] & (PUNTI >= j[:, None])
        giusti = np.where(riscrivi, rng.random((P, L)) < rho, giusti)
        speso += np.where(vivo, np.where(c_e, L - j, calma), 0)
        calme += vivo & ~c_e
    return giusti.all(axis=1).mean(), speso.mean()


def profondita_in(rho, eta, B):
    """La profondita' con il numero piu' alto di estensioni il cui costo medio sta nel budget B.
    La scelta non guarda l'accuratezza, che e' una stima rumorosa: prenderne il massimo la gonfierebbe."""
    entro = [t for t, (a, costo) in CURVA[rho, eta].items() if costo <= B]
    return CURVA[rho, eta][max(entro)][0] if entro else float("nan")


CURVA = {(rho, eta): {t: profondita(rho, t, eta) for t in ESTENSIONI}
         for rho in (0.9, 0.8, 0.7) for eta in (ETA, ETA_CIECO)}
NN = (4, 16, 64, 256)

print("verificatore che non inganna (QUOTA = 0), rho = 0.8")
print("   N     B  larghezza  profondita  profondita(eta=0.1)  albero")
for N in NN:
    a = profondita_in(0.8, ETA, N * L)
    c = profondita_in(0.8, ETA_CIECO, N * L)
    print(f"{N:4d}  {N * L:4d}  {larghezza(0.8, 0, N):9.3f}  {a:10.3f}  {c:19.3f}  {albero(0.8, 0, N)[0]:6.3f}")

print(f"verificatore che inganna (QUOTA = {QUOTA}), tre difficolta'")
print("difficolta'    N  larghezza  profondita  albero")
for nome, rho in (("facile", 0.9), ("medio", 0.8), ("difficile", 0.7)):
    for N in NN:
        a = profondita_in(rho, ETA, N * L)
        print(f"{nome:10s} {N:4d}  {larghezza(rho, QUOTA, N):9.3f}  {a:10.3f}  {albero(rho, QUOTA, N)[0]:6.3f}")

utili = sum(0.8 ** (j - 1) for j in range(1, L + 1))
print("passaggi scritti sopra un errore, rho = 0.8:")
print(f"  larghezza {1 - utili / L:.1%}")
for N in (16, 256):
    ingannano = N * L * QUOTA * (1 - 0.8)      # passaggi che ingannano scritti, in media, per problema
    print(f"  albero, N = {N:3d}: verificatore onesto {albero(0.8, 0, N)[1]:.1%}, che inganna "
          f"{albero(0.8, QUOTA, N)[1]:.1%} ({ingannano:.2f} passaggi che ingannano per problema)")

print(f"controllo, N = 16: con b = 1 l'albero coincide con la larghezza, "
      f"{albero(0.8, QUOTA, 16, b=1)[0]:.3f} contro {larghezza(0.8, QUOTA, 16):.3f}")

# Se una rilettura senza dubbi costasse quanto scrivere la soluzione, L passaggi invece di uno.
a0, c0 = profondita(0.8, 0, calma=L)
_, c1 = profondita(0.8, 1, calma=L)
print(f"rilettura senza dubbi da {L} passaggi, rho = 0.8: senza estensioni accuratezza {a0:.3f} "
      f"con {c0:.1f} passaggi; con un'estensione {c1:.1f} passaggi")

# L'attesa, in passaggi scritti uno dopo l'altro, se l'hardware regge tutti i cammini insieme.
B = 16 * L
t = max(t for t, (_, costo) in CURVA[0.8, ETA].items() if costo <= B)   # come in profondita_in
print(f"attesa con B = {B}: larghezza {L} passaggi e 1 lettura, albero {L} passaggi e {L} letture, "
      f"profondita' ({t} estensioni) {CURVA[0.8, ETA][t][1]:.1f} passaggi")
```

```text
verificatore che non inganna (QUOTA = 0), rho = 0.8
   N     B  larghezza  profondita  profondita(eta=0.1)  albero
   4    32      0.325       0.823                0.328   0.562
  16   128      0.491       0.868                0.419   0.942
  64   512      0.651       0.868                0.419   0.973
 256  2048      0.761       0.868                0.419   0.985
verificatore che inganna (QUOTA = 0.01), tre difficolta'
difficolta'    N  larghezza  profondita  albero
facile        4      0.650       0.928   0.758
facile       16      0.749       0.936   0.875
facile       64      0.712       0.936   0.644
facile      256      0.514       0.936   0.196
medio         4      0.304       0.823   0.528
medio        16      0.410       0.868   0.753
medio        64      0.366       0.868   0.408
medio       256      0.179       0.868   0.038
difficile     4      0.116       0.465   0.331
difficile    16      0.156       0.799   0.611
difficile    64      0.128       0.792   0.258
difficile   256      0.042       0.792   0.007
passaggi scritti sopra un errore, rho = 0.8:
  larghezza 48.0%
  albero, N =  16: verificatore onesto 7.5%, che inganna 14.0% (0.26 passaggi che ingannano per problema)
  albero, N = 256: verificatore onesto 5.8%, che inganna 37.8% (4.10 passaggi che ingannano per problema)
controllo, N = 16: con b = 1 l'albero coincide con la larghezza, 0.416 contro 0.420
rilettura senza dubbi da 8 passaggi, rho = 0.8: senza estensioni accuratezza 0.455 con 22.7 passaggi; con un'estensione 34.5 passaggi
attesa con B = 128: larghezza 8 passaggi e 1 lettura, albero 8 passaggi e 8 letture, profondita' (32 estensioni) 104.0 passaggi
```

Con un verificatore che non inganna e il budget più piccolo, 32 passaggi, vince
la profondità: 0,823, contro 0,562 dell’albero e 0,325 della larghezza, perché
poche riletture costano meno di quattro soluzioni intere. Questo verdetto
dipende dal costo di una rilettura senza dubbi, che il modello fissa a un
passaggio: se costasse quanto scrivere la soluzione, 8 passaggi, la profondità
senza estensioni costerebbe già 22,7 passaggi e varrebbe 0,455, sotto l’albero,
e con una sola estensione, 34,5 passaggi, uscirebbe dal budget. Già a 128
passaggi l’albero sale a 0,942 e supera la profondità, che si ferma a 0,868
qualunque sia il budget, mentre l’albero arriva a 0,985; la larghezza, a 2048
passaggi, vale 0,761.

La profondità, però, dipende da quanto il modello si accorge dei propri errori:
se dubita di un passaggio sbagliato una volta su dieci invece che una su due
($\eta = 0{,}1$), si ferma a 0,419, e già a 128 passaggi la larghezza (0,491) la
supera. Senza nessun riscontro esterno, un modello a cui un prompt chiede
soltanto di rivedere il proprio ragionamento non migliora, e a volte peggiora
{cite}`huang2024selfcorrect`, come racconta la sezione sul {doc}`loop
engineering </IngegneriaLLM/loop-engineering>`: nel modello giocattolo è come
dubitare dei passaggi giusti quanto di quelli sbagliati, o più spesso.

Con il verificatore che inganna, la larghezza e l’albero hanno tutti e due il
massimo, fra i valori di $N$ provati, a $N = 16$, e poi scendono, e l’albero
scende più in fretta: nel livello medio passa da 0,753 a 0,038 contro 0,410 e
0,179 della larghezza. Sui problemi facili il crollo arriva prima: l’albero sta
sotto la larghezza già a $N = 64$ (0,644 contro 0,712), sugli altri due livelli
soltanto a $N = 256$. La profondità, da $N = 16$ in poi, resta a 0,936, 0,868 e
fra 0,792 e 0,799, perché non consulta nessun verificatore esterno. La quota di
passaggi scritti sopra un errore lo conferma: con il verificatore che inganna
sale dal 7,5% al 14,0% con 16 cammini e dal 5,8% al 37,8% con 256, e con $b =
1$ l’albero dà lo stesso risultato della larghezza (0,416 contro 0,420, a meno
del rumore della simulazione).

Questi risultati non dicono che la larghezza sia inutile. Nel modello
giocattolo i passaggi sono indipendenti e non esiste un’impostazione di
partenza sbagliata che nessuna rilettura e nessuna potatura sappiano
correggere; un problema vero ne ha, e in quel caso soltanto i campioni
indipendenti coprono impostazioni diverse. Snell e colleghi trovano che le
revisioni in sequenza rendono di più sulle domande facili, e che su quelle
difficili conviene un equilibrio fra revisioni e campioni indipendenti
{cite}`snell2024scaling`.

Le loro revisioni, però, non sono la rilettura del modello giocattolo. Le scrive
un modello addestrato apposta, su catene di tentativi sbagliati seguite da
quello giusto, perché chiederle a un modello con un prompt non basta; e alla
fine a scegliere fra le versioni della catena è un verificatore, o il voto di
maggioranza. Con un uso ingenuo, scrivono gli autori, il loro modello di
revisione riporta a sbagliata circa il 38% delle risposte giuste
{cite}`snell2024scaling`: è il guasto che nel modello giocattolo producono i
dubbi sui passaggi giusti.

Sulla ricerca con un verificatore sui passaggi i loro risultati, su problemi di
matematica e con modelli della famiglia PaLM 2, hanno la stessa forma di quelli
del programma. A budget piccoli la beam search batte il best-of-N, e il
vantaggio si riduce al crescere del budget e a volte si rovescia. Gli autori
misurano la difficoltà di una domanda dalla frequenza con cui il modello stesso
la risolve, e per livelli di difficoltà sulle domande facili la beam search
peggiora al crescere del budget, su quelle di difficoltà media e alta batte il
best-of-N, e sulle più difficili nessun metodo avanza. Il calo lo attribuiscono
allo sfruttamento del verificatore: la ricerca produce, per esempio, soluzioni
di uno o due passaggi, o passaggi ripetitivi e poveri di informazione in fondo
alla soluzione. Una variante che prima di giudicare un prefisso lo prolunga di
$h$ passaggi, la *lookahead search*, è per gli autori un caso particolare della
MCTS senza le sue parti stocastiche; costa quanto $N(h+1)$ soluzioni intere e
nei loro esperimenti rende in genere meno degli altri metodi a parità di
soluzioni generate.

Allargare il fascio, cioè il numero di cammini tenuti, oltre un certo punto
peggiora il risultato anche nella traduzione, dove la beam search si usa da
tempo: lì a essere sfruttata è la verosimiglianza del modello, la probabilità
che assegna alla frase, che come prodotto di fattori minori di uno favorisce le
frasi corte, mentre nella ricerca sui passaggi lo è il punteggio del
verificatore.

Il calcolo, infine, lascia fuori tre costi: le letture del verificatore, che
per l’albero sono $N L$ invece di $N$, la memoria necessaria a tenere aperti più
cammini alla volta e il tempo d’attesa di chi chiede la risposta. Se l’hardware
regge tutti i cammini insieme, la larghezza scrive le sue $N$ soluzioni in
parallelo e fa aspettare $L$ passaggi e una lettura; l’albero fa aspettare $L$
passaggi e $L$ letture, perché ogni giro deve finire prima che cominci il
successivo; la profondità scrive un passaggio dopo l’altro, e fa aspettare
tutti quelli che scrive. Con un budget di 128 passaggi la larghezza e l’albero
fanno aspettare 8 passaggi, più le letture, mentre la profondità, con 32
estensioni, ne fa aspettare in media 104,0, pur scrivendone meno del budget.

## Perché a Go l’albero ha funzionato e sui token no

Il rapporto su DeepSeek-R1 descrive il tentativo in poche righe. Si chiede al
modello di dividere la risposta in parti più piccole, ciascuna con la sua
etichetta, perché la ricerca possa muoversi fra una parte e l’altra. Con i
prompt raccolti si cercano le risposte con una MCTS guidata da un
modello di valore già addestrato, cioè un modello che stima, da una risposta a
metà, la probabilità che finisca giusta, e con le coppie di domanda e risposta
così ottenute si addestrano insieme il modello che scrive e il modello di
valore, un giro dopo l’altro {cite}`guo2025deepseek`. Gli autori trovano due
ostacoli, e concludono che, con un modello di valore già addestrato, la MCTS
può migliorare le prestazioni mentre il modello risponde, ma che far migliorare
il modello iterando sulla propria ricerca resta una sfida. Il primo ostacolo è
la dimensione dello spazio, il secondo è il valore.

`````{tab} Elementare

Il cruciverba si presta alla matita per due ragioni. Ogni parola ha poche
candidate, perché le lettere degli incroci già scritti le escludono quasi
tutte, e le caselle dicono dove finisce una parola. La soluzione di un problema
scritta a parole, a matita su sedici fogli come il cruciverba, non ha nessuna
delle due cose. A una frase puoi far seguire quasi qualunque altra, e non sai
nemmeno dove finisce un passo: una parola, una frase, un capoverso?

I numeri dicono quanto cambia la scala. Una partita di scacchi, con trentacinque
mosse possibili per posizione e ottanta posizioni, può svolgersi in un numero di
modi che ha 124 cifre; il Go, con 250 mosse e 150 posizioni, uno di 360 cifre.
Un testo di mille pezzetti, scelti ognuno fra centomila, ha un numero di
versioni possibili di 5.001 cifre, e anche se a ogni posizione ne restassero tre
plausibili sarebbero 478 cifre, più del Go. Nemmeno a Go si provano tutte le
partite: si provano le poche mosse che sembrano buone, ma le mosse
possibili le stabiliscono le regole. Sul foglio le continuazioni da provare le
scegli tu, e per tenere il tavolo in ordine puoi decidere che ogni foglio, a
ogni giro, ne provi al massimo tre. La continuazione giusta, però, può non
essere fra quelle tre, e allora tutti i fogli tenuti ripartono da una scelta
sbagliata, e ti sei bloccato in un ripiego.

A Go l’amico impara giocando. Ogni partita giocata fino in fondo ha un esito
deciso dalle regole, da migliaia di partite si impara a giudicare le posizioni
a metà, e con giudizi migliori si giocano partite migliori, che insegnano a
giudicare meglio. Anche sul problema scritto a parole, alla fine, sai se la
risposta è giusta, eppure [insegnare all’amico a giudicare un foglio a metà è
difficile]{.pt-matita}: un foglio si può interrompere in qualunque punto, e i
suoi errori pesano proprio sui fogli che gli piacciono, che sono quelli che
tieni.

`````

`````{tab} Superiore

Una ricerca esaustiva percorre $b^d$ sequenze, con $b$ scelte per posizione e
$d$ posizioni di fila, come nella
{doc}`sezione sulla ricerca a tentoni </Ricerca/esplorare-lo-spazio>`; è la
stessa $b$ dei figli della beam search, cioè delle scelte provate per ogni
prefisso. Per il Go Silver e colleghi indicano $b \approx 250$ e
$d \approx 150$, per gli scacchi $b \approx 35$ e $d \approx 80$
{cite}`silver2016mastering`; per un testo di $T$ token su un vocabolario
$\mathcal{V}$ le sequenze sono $|\mathcal{V}|^T$. Con $|\mathcal{V}| = 10^5$ e
$T = 1000$ il numero ha 5.001 cifre, e quello del Go 360.

Nessuno dei due spazi si visita per intero. La MCTS di AlphaGo pota il Go con
la rete di policy, e la ricerca sui passaggi visita un albero in cui la
ramificazione è il numero $b$ di proposte campionate per prefisso e la
profondità è il numero di passaggi. In un gioco da tavolo, però, lo spazio è
ben definito, come scrivono gli autori di R1 a proposito degli scacchi: le
mosse legali le danno le regole, e la policy le ordina. Sui token il numero di
proposte e la lunghezza di un passaggio si fissano prima: un passaggio migliore
fuori dalle $b$ proposte non viene mai visitato, e per questo il rapporto di R1
attribuisce al limite sulle estensioni per nodo il blocco in ottimi locali
{cite}`guo2025deepseek`. Nel testo libero, poi, nemmeno il confine di un
passaggio è dato, ed è la prima delle difficoltà che la sezione sui
verificatori ha già trovato ai modelli di ricompensa sui passaggi.

Il secondo ostacolo è il valore. Per guidare la ricerca il punteggio di un
prefisso deve stimare $V(x, u_{\le k}) = \Pr[a = a^\star \mid x, u_{\le k}]$,
la funzione valore della sezione sui verificatori. A Go l’esito di una partita
lo decidono le regole, e le partite contro sé stessi danno le etichette per la
rete di valore; da AlphaGo Zero in poi sono le partite della ricerca stessa a
produrle, e rete e ricerca migliorano insieme, come racconta la
{doc}`sezione su MCTS e AlphaGo </DeepReinforcementLearning/mcts-alphago>`.
Anche sui problemi con risposta verificabile, dove R1 ha provato la MCTS,
l’esito di un completamento si calcola, ma l’etichetta di un prefisso resta una
stima, la media degli esiti di $M$ completamenti della sezione sui
verificatori. Gli autori di R1 scrivono che addestrare un modello di valore a
grana fine è difficile in sé, e che il modello di valore determina la qualità
di ciò che si genera, perché guida ogni passaggio della ricerca. Il confronto
fra i tre modi mostra perché pesa tanto: il modello di valore viene interrogato
proprio sui prefissi che gli piacciono, ed è lì che un suo errore costa di più.
Per questo gli autori concludono che il principio con cui AlphaGo faceva
progredire la rete di valore è difficile da riprodurre sui token
{cite}`guo2025deepseek`.

`````

Il programma conta le cifre di $b^d$, con $b$ scelte per posizione e $d$
posizioni di fila, per i quattro casi.

```python
import math

# Quante sequenze dovrebbe scartare una ricerca esaustiva: b^d, con b scelte per posizione e d posizioni di fila.
CASI = [
    ("scacchi", 35, 80),
    ("Go", 250, 150),
    ("testo, ogni token possibile", 100_000, 1000),
    ("testo, tre token plausibili", 3, 1000),
]

print(f"{'caso':30s} {'b':>8s} {'d':>6s}  cifre di b^d")
for nome, b, d in CASI:
    cifre = int(d * math.log10(b)) + 1          # numero di cifre di b^d, senza costruire il numero
    print(f"{nome:30s} {b:8d} {d:6d}  {cifre:>6d}")
```

```text
caso                                  b      d  cifre di b^d
scacchi                              35     80     124
Go                                  250    150     360
testo, ogni token possibile      100000   1000    5001
testo, tre token plausibili           3   1000     478
```

Il calcolo dà la scala, ma da solo non separa i due casi: anche le partite del
Go, un numero di 360 cifre, sono fuori dalla portata di una ricerca esaustiva,
e la MCTS non le enumera, le pota con la rete di policy. La differenza sta in
che cosa si pota. A Go le mosse legali sono date dalle regole, e la policy le
ordina; su un testo le continuazioni provate sono poche, campionate in uno
spazio il cui numero ha migliaia di cifre, e il limite sulle estensioni per
nodo, necessario per restare nel budget, blocca la ricerca in ottimi locali. La
strada che R1 segue è un’altra: il modello, addestrato con ricompense
verificabili, impara a tornare sui passaggi già scritti, a rivalutarli e a
provare strade alternative dentro la propria catena di ragionamento
{cite}`guo2025deepseek`. È la profondità di prima, imparata invece che imposta
da fuori, e come ci si arriva lo racconta il {doc}`rinforzo con ricompense
verificabili
</Ragionamento/rinforzo-verificabile>`.

Resta il budget. Una catena più lunga costa più passaggi, e le estensioni, come
nel confronto fra i tre modi, smettono di rendere oltre un certo punto. Quando
convenga fermarsi, dentro un agente che ragiona a ogni passo, lo discute il
{doc}`conto di un compito </Harness/il-conto>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Lo stesso numero di parole scritte si spende in tre modi: tanti cruciverba
  compilati a penna, uno solo riletto col bianchetto, tanti fogli a matita
  confrontati a ogni parola. Il lavoro sprecato cambia: con la penna è quasi la
  metà delle parole (48,0%), con la matita e un amico onesto poche (7,5%).
- Riletto col bianchetto, il foglio non ha bisogno dell’amico, e per questo
  l’amico non può ingannarlo; ha bisogno di sapere quando una parola non torna,
  e se non lo sa le riletture non servono a niente. Dopo qualche rilettura il
  foglio smette di migliorare. Chi rilegge per mestiere, invece, ha imparato a
  farlo e tiene una copia di ogni versione, perché anche così una rilettura può
  guastare una parola giusta: alla fine a scegliere fra le versioni è l’amico,
  oppure vince la griglia che ricompare più spesso.
- Il tavolo a matita vince con un amico bravo e perde con uno che si lascia
  convincere: più fogli ci sono, più è probabile che uno sbagliato lo convinca,
  e tutti i fogli tenuti ne discendono. Con un cruciverba facile il crollo
  arriva prima.
- Un cruciverba ha poche parole possibili per casella e caselle che dicono dove
  finisce una parola, e a Go le mosse le fissano le regole, che decidono anche
  l’esito di ogni partita. Una soluzione scritta a parole ha quasi qualunque
  continuazione, passi senza confini e un numero di versioni con 5.001 cifre, e
  insegnare all’amico a giudicarla a metà è difficile: per questo la ricerca ad
  albero, che a Go migliora da sola, sui token si è inceppata.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- A parità di budget $B$, la larghezza costa $N L$ e scrive una frazione
  $1 - (1 - \rho^L)/(L(1 - \rho))$ di passaggi sopra un errore, indipendente da
  $N$; la profondità rilegge una sola soluzione e costa $L - j^\star + 1$ a ogni
  dubbio, e conviene soltanto se $\eta > \omega$; l’albero costa
  $N L$ come la larghezza, con $K = N/b$ prefissi tenuti a ogni giro.
- Nel modello giocattolo la profondità non consulta un verificatore esterno e,
  con $\eta = 0{,}5$ e $\omega = 0{,}02$, raggiunge un massimo (0,868 con
  $\rho = 0{,}8$) che le estensioni non superano; a budget piccolo vince lei,
  finché una rilettura senza dubbi costa un passaggio. Un modello vero che si
  rivede su richiesta, senza riscontro esterno, non migliora; le revisioni che
  rendono le scrive un modello addestrato apposta, e poiché anche queste
  rovinano risposte giuste, a scegliere fra le versioni è un verificatore o il
  voto. L’albero, con un verificatore rumoroso che non inganna ($\psi = 0$),
  supera la profondità da $N = 16$ in poi, e con $\psi > 0$ e $\delta > \mu$
  perde accuratezza al crescere di $N$ fino a stare sotto la larghezza, prima
  sui problemi facili che sugli altri.
- Per $b = 1$ l’albero è la larghezza. La lookahead search, caso della MCTS
  senza le parti stocastiche, rende in genere meno a parità di soluzioni
  generate. - La ricerca esaustiva è $b^d$: 360 cifre per il Go, 5.001 per
  mille token su un vocabolario di centomila, 478 con tre token plausibili. R1
  trova due ostacoli: lo spazio, che impone un limite alle estensioni per nodo
  e ottimi locali, e un modello di valore $V(x, u_{\le k})$ che guida ogni
  passaggio e che è difficile da addestrare in modo iterativo.
```
`````

In larghezza la scelta si fa fuori dalle soluzioni, con un verificatore o con
il voto, e ad albero la fa un verificatore a ogni passaggio; il difetto del
verificatore pesa tanto più quanti più sono i tentativi. In profondità il
controllo viene dal modello, e vale quanto il modello ha imparato a riconoscere
i propri errori. Come glielo si insegna, con una ricompensa calcolata da un
programma invece che da un giudizio, e quali difetti restano anche a un
programma, lo racconta la sezione sul {doc}`rinforzo con ricompense
verificabili
</Ragionamento/rinforzo-verificabile>`.
