---
titolo_ricerca: "Modelli più leggeri: quantizzazione, pruning, distillazione"
descrizione: "Addestrare un modello e farlo rispondere chiedono cose diverse: le
  tre leve per alleggerirlo, cioè meno bit, meno pesi e un modello più piccolo
  che imita."
---
# Efficienza: il modello che si addestra e quello che si usa

```{image} ../figures/aperture/efficienza.png
:class: pt-apertura only-light
:width: 100%
:alt: Una falena che esce dal bozzolo appeso a un ramoscello.
```

```{image} ../figures/aperture/efficienza-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una falena che esce dal bozzolo appeso a un ramoscello.
```

Molti insetti vivono due vite molto diverse, quella della larva e quella
dell’adulto. La larva è fatta per mangiare: è lenta e molle, e il suo apparato
digerente occupa quasi tutto lo spazio disponibile. L’adulto è un animale
completamente diverso, fatto per volare e riprodursi, e nessuno dei due
saprebbe svolgere il compito dell’altro.

Con questa immagine si apre l'articolo di Hinton, Vinyals e Dean sulla
distillazione, e la seconda frase del passo contiene la tesi di tutto il
discorso sull'efficienza:

> Many insects have a larval form that is optimized for extracting energy and
> nutrients from the environment and a completely different adult form that is
> optimized for the very different requirements of traveling and reproduction.
> In large-scale machine learning, we typically use very similar models for the
> training stage and the deployment stage despite their very different
> requirements: […]
>
> Hinton, Vinyals e Dean, *Distilling the Knowledge in a Neural Network*
> (2015) {cite}`hinton2015distilling`

In italiano la tesi è questa: nell’apprendimento automatico su larga scala
usiamo di solito modelli molto simili nella fase di addestramento e in quella
di messa in produzione (*deployment*). Le due fasi, però, hanno esigenze
molto diverse.

Addestrare un modello, infatti, vuol dire elaborare per settimane una grande
quantità di dati. Costa tempo e denaro, ma nel frattempo nessuno aspetta una
risposta. Per rispondere, invece, il modello deve stare nella memoria di una
macchina e restituire un risultato mentre una persona guarda lo schermo.
Eppure il modello che si mette in produzione è quasi sempre la larva, cioè lo
stesso modello che è stato addestrato. Resta quindi da capire come si
costruisce la farfalla, un modello fatto per rispondere.

In questo capitolo misuriamo prima il problema, poi distinguiamo le tre leve
con cui si riduce un modello troppo grande. A ciascuna leva è dedicata una
sezione, e una quarta sezione spiega perché un modello che sta in memoria non
per questo risponde in fretta.

## Il problema, in due numeri

Il problema si misura con due numeri: quanti parametri ha il modello, $P$, e
quanti bit occupa ciascun parametro, $b$. I parametri sono i pesi, cioè i
numeri che la rete ha imparato. Nell'esempio d'apertura del
{doc}`parallelismo distribuito </GPU/parallelismo-distribuito>` lo spazio che
occupano è già stato misurato in byte: quattro byte per parametro in
precisione piena e due in mezza precisione.

I bit sono le cifre binarie con cui un computer scrive qualunque dato, e ogni
bit in più raddoppia il numero di valori diversi che si possono
rappresentare. Con $b$ bit i valori possibili sono quindi $2^b$, ad esempio
quattro con due bit, sedici con quattro e duecentocinquantasei con otto.

Otto bit formano un byte. Lo spazio occupato dai pesi si ottiene perciò
moltiplicando il numero di parametri per i bit di ciascuno e dividendo per
otto. In formula, i pesi occupano $P \cdot b / 8$ byte. Si noti che niente
obbliga a fermarsi ai sedici bit della mezza precisione: i bit per parametro
possono essere anche otto, o soltanto quattro.

```python
PARAMETRI = 7_000_000_000     # sette miliardi di parametri
SCHEDA_GB = 16                # la scheda grafica ha sedici gigabyte di memoria

print(f"{'formato':<9} {'bit':>4} {'peso':>10}   ci sta nella scheda?")
for nome, bit in (("float32", 32), ("float16", 16), ("int8", 8), ("int4", 4)):
    gb = PARAMETRI * bit / 8 / 1e9
    print(f"{nome:<9} {bit:>4} {gb:>7.1f} GB   {'sì' if gb < SCHEDA_GB else 'no'}")
```

```text
formato    bit       peso   ci sta nella scheda?
float32     32    28.0 GB   no
float16     16    14.0 GB   sì
int8         8     7.0 GB   sì
int4         4     3.5 GB   sì
```

I formati portano il nome che hanno nel codice: `float` per i numeri in
virgola mobile e `int` per gli interi, seguito dal numero di bit. La prima
riga e l'ultima descrivono lo stesso modello, con gli stessi parametri,
addestrato una volta sola. Nel formato della prima riga il modello non sta
nella memoria della scheda, mentre in quello dell’ultima ci starebbe quattro
volte e mezzo, una copia accanto all’altra. Fra le due righe [non c’è nessun
addestramento in più: gli stessi parametri sono scritti con meno
cifre]{.pt-matita}, cioè arrotondati.

La colonna di destra, però, tiene conto dei soli pesi. Per eseguire il
modello serve altro spazio, per i risultati intermedi del calcolo e per la
memoria di ciò che il modello ha già letto. Di conseguenza la riga a sedici
bit, che lascia due gigabyte esatti di margine, nella pratica è più vicina al
limite di quanto sembri.

## Le tre leve

Un modello troppo grande si può ridurre in tre modi. [Sono tre operazioni che
agiscono su aspetti diversi del modello, e non la stessa idea considerata da
tre punti di vista]{.pt-matita}. Per questo si possono usare tutte e tre
insieme.

La prima leva toglie bit a ogni parametro. I parametri restano tutti e la
forma della rete non cambia; cambia soltanto il numero di cifre con cui si
scrive ciascun parametro. In altri termini, la prima leva agisce sul secondo
dei due numeri che misurano il problema, i bit per parametro. Si chiama
**quantizzazione** (*quantization*), ed è la più conveniente delle tre,
perché dà il risultato maggiore in rapporto al lavoro che richiede.

La seconda leva toglie parametri. La forma della rete resta la stessa, ma una
parte dei suoi collegamenti viene posta a zero, e in linea di principio non
servirebbe più né tenere in memoria i collegamenti azzerati né moltiplicarli.
Questa leva prende il nome di **potatura** (*pruning*). Fra le tre è quella
che promette di più, ma mantiene meno di quanto promette, per il modo in cui
i computer eseguono le moltiplicazioni.

La terza leva costruisce un modello più piccolo, che impara da quello grande.
In questo caso non si riduce niente, perché il secondo modello è piccolo fin
dall'inizio e gli si insegna a comportarsi come il primo. È la
**distillazione** (*knowledge distillation*), l’unica delle tre in cui il
modello finale è un oggetto nuovo.

La differenza fra le tre leve si vede applicandole a una stessa matrice di
pesi $\mathbf{W}$, cioè alla griglia di numeri che uno strato moltiplica per
gli ingressi che riceve ({numref}`fig-tre-leve`). Ciascuna leva agisce su un
aspetto diverso della matrice: la prima sui valori che ogni elemento può
assumere (nel disegno, le sfumature), la seconda sugli elementi diversi da
zero (le caselle piene), la terza sulla forma di $\mathbf{W}$.

```{figure} ../figures/tre-leve.svg
:name: fig-tre-leve
:alt: "Quattro griglie affiancate che rappresentano la stessa matrice di pesi. La prima, «com’è», è una griglia otto per otto in cui le caselle hanno decine di sfumature diverse. La seconda, «meno bit», ha la stessa griglia otto per otto ma le sfumature sono soltanto 4, ripetute. La terza, «meno pesi», ha la griglia otto per otto con 33 caselle vuote e tratteggiate e 31 piene. La quarta, «più piccolo», è una griglia quattro per quattro, con sfumature sue. Sotto ciascuna, quanti pesi restano."
:width: 100%

Il primo riquadro mostra la matrice com’è; gli altri tre mostrano le tre leve
applicate alla stessa matrice. Togliere bit non cambia il numero delle
caselle, ma il numero di sfumature diverse che una casella può avere: nel
secondo riquadro sono quattro, che corrispondono a due bit per casella.
Togliere pesi lascia le sfumature e svuota una parte delle caselle. Costruire
un modello più piccolo cambia la griglia.
```

Esiste poi una quarta via per ottenere risposte più rapide, di natura diversa
dalle tre leve: non modifica il modello, ma il modo in cui lo si fa lavorare
mentre risponde. Ad esempio, si possono conservare i calcoli già fatti invece
di rifarli, servire molte richieste insieme, oppure far scrivere una bozza a
un modello piccolo e farla controllare a quello grande. Di queste tecniche si
occupano la {doc}`sezione sui grandi modelli linguistici </Transformers/llm>`
e quella su {doc}`LLMOps </MLOps/llmops>`. Si trovano lì perché non cambiano
il modello: lo spiega la sezione su
{doc}`come far rispondere in fretta <far-rispondere-in-fretta>`.

## Tre piani, tre compiti

L’efficienza di un modello si studia su tre piani, e a ciascuno corrisponde un
compito diverso.

Il piano inferiore è l’hardware, e lo spiega il {doc}`capitolo sulla GPU
</GPU/overview>`: com’è fatta la memoria di una scheda, perché i byte che si
spostano contano più dei calcoli che si eseguono, come si scrive un calcolo
che la sfrutti.

Il piano superiore è il servizio, e lo spiega il {doc}`capitolo su MLOps
</MLOps/overview>`: come si rende un modello raggiungibile a un indirizzo a
cui altri programmi possano rivolgersi, che cosa si promette a chi lo usa,
come si misura se la promessa è rispettata.

Il piano intermedio, quello delle tre leve, è il meccanismo: perché quattro
bit bastano, che cosa smette di funzionare quando non bastano, che cosa perde
davvero un modello piccolo che imita quello grande. Su questo piano la
domanda non è come si mette in produzione un modello, ma perché funziona il
modello che si mette in produzione.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Addestrare un modello e farlo rispondere sono due compiti diversi.
  L'addestramento può durare settimane, perché nessuno aspetta una risposta;
  per rispondere, il modello deve stare nella memoria di una macchina e
  restituire subito il risultato. Quasi sempre, però, si mette in produzione
  lo stesso identico modello che si è addestrato.
- Un modello da sette miliardi di parametri occupa 28 GB se ogni parametro si
  scrive con trentadue bit, e 3,5 GB se si scrive con quattro. È lo stesso
  modello, con i numeri scritti con meno cifre, cioè arrotondati.
- Le tre leve per ridurre un modello sono davvero tre operazioni diverse:
  usare meno bit per ogni parametro (la quantizzazione), togliere una parte
  dei parametri (la potatura), oppure costruire un modello nuovo e più
  piccolo, che impara da quello grande (la distillazione).
- Con ogni leva si perde sempre qualcosa, e di ciascuna serve sapere non
  soltanto che esiste, ma che cosa fa perdere.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- I pesi di un modello occupano $P \cdot b / 8$ byte, dove $P$ è il numero di
  parametri e $b$ il numero di bit per parametro. A parità di $P$, passare da
  $b = 32$ a $b = 4$ riduce l'occupazione di un fattore otto. Questa non è
  però tutta la memoria che serve. La quantizzazione a gruppi richiede le sue
  scale (il sei per cento in più a quattro bit con gruppi da
  sessantaquattro), e durante il servizio si aggiungono le attivazioni e la
  cache che cresce con la conversazione.
- Le tre leve agiscono sui due fattori dello stesso prodotto: la
  quantizzazione su $b$, la potatura e la distillazione su $P$. Le ultime due
  agiscono però in modi diversi. La potatura azzera una parte degli elementi
  di una matrice che conserva la propria forma, e l'occupazione in byte
  diminuisce solo se la matrice si salva in formato sparso, nel quale per
  ogni peso conservato si memorizza anche il suo indice. La distillazione
  cambia la forma della matrice.
- Le tre leve sono componibili, e nella pratica si compongono. Ad esempio, un
  modello distillato si pota e un modello potato si quantizza, nell'ordine in
  cui la {doc}`prova sulla potatura <meno-pesi>` compone potatura e
  quantizzazione. Non è componibile, invece, il budget di errore: ogni
  leva ne consuma una parte, e le perdite non si sommano in modo prevedibile.
- Nella generazione, che produce un token per passo, il tempo di risposta è
  governato dai byte che si spostano più che dai calcoli che si eseguono,
  come descrive il modello roofline della {doc}`sezione sulla gerarchia della
  memoria </GPU/gerarchia-memoria>`. Ridurre il modello aiuta, perché i byte
  da spostare diminuiscono, ma non basta: producendo un token per passo si
  resta comunque limitati dalla banda. La lettura del testo in ingresso
  elabora $k$ token insieme, con intensità aritmetica $k$ a sedici bit, e
  passa nel regime dominato dal calcolo solo quando $k$ supera il ginocchio
  della macchina, che è nell'ordine delle centinaia.
```

`````

La prima leva è la più conveniente delle tre, ed è anche la più difficile da
spiegare, perché pone una domanda scomoda. Come fa un modello a funzionare
quasi come prima, se a ogni parametro si tolgono ventotto bit su trentadue e
ne restano quattro? Risponde la sezione {doc}`Meno bit
</Efficienza/meno-bit>`, e la risposta comincia dal supermercato.
