---
titolo_ricerca: "Iperparametri: griglia, ricerca casuale e bayesiana"
descrizione: "Come si scelgono gli iperparametri di un modello: grid search,
  random search, successive halving, Hyperband e ottimizzazione bayesiana, con
  il codice."
---
# Trovare gli iperparametri

Nel dicembre 2017, sul palco di NIPS, la più importante conferenza mondiale di
machine learning (oggi si chiama NeurIPS), Ali Rahimi ricevette un premio per
un lavoro di dieci anni prima. Ne approfittò per dire una cosa scomoda: «il
machine learning è diventato alchimia».

La sua critica non riguardava i risultati, che ci sono, ma le fondamenta:
facciamo funzionare le cose, disse, senza sapere *perché* funzionino. A
sostegno portò tre esempi. Il primo era un problema minuscolo su cui la discesa
del gradiente rallenta fino quasi a fermarsi prima di arrivare in fondo, benché
in quel punto il terreno sia ancora in pendenza. Il secondo era una tecnica che
a quel tempo tutti inserivano nelle reti e di cui, a suo dire, «come disciplina
non sappiamo quasi niente»: la *batch normalization*, descritta nella
{doc}`sezione su come far funzionare le reti profonde
</DeepLearning/ottimizzazione-regolarizzazione>`.

Il terzo era la storia di un sistema che aveva smesso di funzionare senza che
nessuno capisse perché: qualcuno aveva cambiato il modo in cui una libreria
arrotondava i numeri, e l'errore era passato da meno del 25% a circa il 99,97%.
La spiegazione, arrivata in seguito, smentisce in parte l'aneddoto:
quell'arrotondamento portava a uno un numero che doveva restare appena
inferiore, e da lì nasceva una divisione per zero. Si trattava quindi di un
difetto del programma, non del metodo.

In quel discorso gli iperparametri non furono mai nominati. Eppure è proprio
negli iperparametri che l'alchimia si vede più chiaramente: valori tramandati
di laboratorio in laboratorio come ricette, dosi aggiustate a occhio, risultati
che arrivano senza che nessuno sappia spiegare fino in fondo perché.

Un **iperparametro** (*hyperparameter*) è una grandezza che si fissa prima
dell'addestramento e che l'addestramento non modifica; nel gergo dei
laboratori lo si chiama anche «manopola».

Ne hai già incontrati alcuni. Uno è la lunghezza del passo della discesa del
gradiente, cioè il *learning rate* $\eta$, introdotto con la regressione
lineare. Un altro è la forza della regolarizzazione, la $\lambda$ (la lettera
greca *lambda*) che frena la memorizzazione, vista insieme all'overfitting.
Altri compariranno più avanti, ad esempio la profondità massima di un albero di
decisione e il numero di strati di una rete.

Gli iperparametri non vanno confusi con i parametri, cioè con i numeri interni
del modello che l'addestramento regola. Un iperparametro, invece, resta al
valore che abbiamo scelto, e da quella scelta dipende in larga misura la
qualità del risultato.

La {doc}`sezione su overfitting e validazione
</MachineLearning/overfitting-validazione>` ha già stabilito su quali dati
giudicare questa scelta: sul validation set, o meglio con la cross-validation,
mai sul test. Resta da capire come scegliere le combinazioni di valori da
provare. Regolare gli iperparametri a mano finché il modello «funziona» è
l'alchimia di cui parlava Rahimi; farlo con metodo è un problema di ricerca
(*search*), con algoritmi, costi e trappole propri.

## Provarle tutte: la grid search

L'idea più naturale è la forza bruta: per ogni iperparametro si sceglie un
piccolo numero di valori candidati, si provano tutte le combinazioni e si tiene
quella con il punteggio di validazione migliore. Questo procedimento si chiama
**grid search**, o ricerca a griglia. È esaustivo entro la griglia ed è facile
da parallelizzare, perché ogni combinazione è indipendente dalle altre e si può
valutare su un computer diverso. Il suo difetto è il costo, che cresce
esponenzialmente con il numero di iperparametri.

`````{tab} Elementare

Chi regola una macchina del caffè professionale ha davanti quattro manopole
(macinatura, temperatura, pressione, tempo di estrazione), ognuna con cinque
livelli. Per assaggiare tutte le combinazioni servono
$5 \times 5 \times 5 \times 5 = 625$ caffè.

Un solo assaggio, però, può ingannare: magari quella tazzina è venuta bene per
caso, oppure l'ha giudicata un cliente a cui piace anche il caffè amaro.
Conviene allora far giudicare ogni regolazione da cinque clienti diversi, uno
per tavolo, e guardare il giudizio medio. È ciò che fa la cross-validation,
che a turno tiene da parte un blocco diverso di dati e giudica il modello su
quello. I caffè diventano così $625 \times 5 = 3\,125$.

Se ogni «caffè» è un addestramento di due minuti, il totale è
$3\,125 \times 2 = 6\,250$ minuti, cioè quattro giorni e un terzo con la
macchina sempre accesa. Con una quinta manopola, anch'essa a cinque livelli, le
combinazioni si moltiplicano ancora per cinque, e i giorni diventano quasi
ventidue. Questo fenomeno si chiama **esplosione combinatoria**: ogni manopola
in più non aggiunge prove, le *moltiplica*.

Anche i cinque livelli di ogni manopola vanno scelti, e il criterio cambia da
una manopola all'altra. Per il tempo di estrazione bastano passi uguali: venti,
venticinque, trenta, trentacinque e quaranta secondi. Per la macinatura serve un
passo diverso, e si procede dimezzando, dalla grana del sale grosso a quella
della farina: un millimetro, mezzo, un quarto, un ottavo, un sedicesimo. Con
passi uguali di un quarto di millimetro i livelli sarebbero invece uno, tre
quarti, mezzo, un quarto e zero: quattro assaggi fra le grane grosse, e
nemmeno uno fra il quarto di millimetro e la farina.

Lo stesso calcolo si può fare al contrario, partendo dal tempo disponibile.
Supponi di avere, in un pomeriggio, il tempo per venticinque combinazioni,
ciascuna con i suoi cinque assaggi. Con due manopole puoi provare cinque
livelli per ciascuna, abbastanza per una prova seria; con quattro manopole
restano poco più di due livelli per manopola, cioè il minimo, il massimo e
niente in mezzo. [La griglia, quindi, dà il meglio quando le manopole da
girare sono una o due]{.pt-matita}.

`````

`````{tab} Superiore

Consideriamo $d$ iperparametri, ciascuno con $n$ valori candidati. La griglia è
il prodotto cartesiano $\Lambda = \Lambda_1 \times \dots \times \Lambda_d$, che
contiene $|\Lambda| = n^d$ configurazioni. Indichiamo con
$\boldsymbol{\lambda} \in \Lambda$ una singola configurazione, cioè l'intero
vettore degli iperparametri, di cui la forza di regolarizzazione $\lambda$ è
una componente.

Con la $k$-fold cross-validation il costo sale a $k \cdot n^d$ addestramenti,
ed è quindi esponenziale in $d$. Inoltre, a parità di budget, la risoluzione
lungo ciascuna dimensione è scarsa, appena $n = |\Lambda|^{1/d}$ valori: ad
esempio, con nove prove in due dimensioni si osservano soltanto tre valori per
asse. Per questo motivo [la grid search resta ragionevole per
$d \le 2$]{.pt-matita}. Ha comunque un pregio: i punti sono indipendenti tra
loro, e si possono valutare in parallelo. Per i parametri di scala, come il
learning rate e la forza di regolarizzazione, i candidati si dispongono in
progressione geometrica ($10^{-4}, 10^{-3}, \dots$).

`````

## Il caso batte la griglia: la random search

La prima alternativa sembra una rinuncia: invece di disporre le combinazioni in
una griglia, le si estrae a caso dagli stessi intervalli. Eppure nel 2012 James
Bergstra e Yoshua Bengio mostrarono che questa **ricerca casuale** (*random
search*) trova modelli buoni quanto quelli della griglia, o migliori, in una
frazione del tempo {cite}`bergstra2012random`. La spiegazione è un fatto
osservato: nei loro esperimenti, per la maggior parte dei dataset contavano
pochi iperparametri, e non si sa in anticipo quali.

La {numref}`fig-grid-vs-random` mostra il caso più semplice: due soli
iperparametri, uno decisivo e l'altro ininfluente. Il quadrato rappresenta lo
spazio delle prove possibili, con un iperparametro su ciascun lato, e ogni
pallino è una prova. La curva a campana disegnata sopra il quadrato dà il
punteggio in funzione dell'iperparametro che conta: più la curva è alta,
migliore è il punteggio, e il colmo della campana corrisponde al valore che
stiamo cercando.

```{figure} ../figures/grid-vs-random.svg
:name: fig-grid-vs-random
:alt: Due pannelli affiancati. In ciascuno, un quadrato rappresenta lo spazio di due iperparametri e una curva a campana sopra il quadrato mostra come il punteggio dipende dal solo iperparametro importante, sull'asse orizzontale. A sinistra nove punti in griglia tre per tre si proiettano su appena tre posizioni dell'asse orizzontale; a destra nove punti casuali si proiettano su nove posizioni distinte, e uno cade quasi sul massimo della curva.
:width: 95%

Nove prove in griglia (a sinistra) esplorano appena tre valori
dell'iperparametro che conta, perché sono allineate tre per colonna. Nove prove
casuali (a destra) ne esplorano nove diversi, e una cade quasi sul colmo della
campana.
```

`````{tab} Elementare

Su una vecchia radio la stazione si trova girando la manopola della sintonia;
quella del volume, per trovarla, non serve a nulla. Hai nove tentativi. Se li
disponi in una griglia $3 \times 3$, provi soltanto tre frequenze: ogni colonna
ripete la stessa sintonia con tre volumi diversi, e due tentativi su tre vanno
sprecati. Nove tentativi a caso toccano invece nove frequenze tutte diverse, e
non serve sapere in anticipo quale manopola conti, perché il sorteggio le gira
tutte insieme.

Si può anche calcolare la probabilità che almeno un tentativo trovi la stazione.
Se la stazione si sente su un ventesimo della scala, un tentativo a caso la
manca diciannove volte su venti, e la probabilità di mancarla con tutti i
tentativi si ottiene moltiplicando fra loro tanti diciannove ventesimi quanti
sono i tentativi. [Se i tentativi sono sessanta, la probabilità di mancarla
tutte le volte scende sotto il cinque per cento]{.pt-matita}: novantacinque
volte su cento almeno un tentativo cade sulla stazione. Il calcolo, si noti,
resta lo stesso con due manopole e con venti.

Tutto però dipende da quanto è larga la stazione. Se si sente su un centesimo
della scala invece che su un ventesimo, gli stessi sessanta tentativi la
trovano meno di una volta su due, e nessun sorteggio può rimediare: il caso
aiuta soltanto chi cerca qualcosa di abbastanza largo da essere incontrato per
sbaglio.

Conta anche il modo in cui si sorteggia. Per una manopola i cui livelli si
ottengono dividendo invece che sommando, come la macinatura del caffè, si
estrae prima la fascia (i millesimi, i centesimi o i decimi) e poi il punto
dentro la fascia. Se invece si
sorteggia alla cieca un numero fra un millesimo e uno, novantanove volte su
cento esce un valore sopra il centesimo, e le grane fini restano fuori dalla
ricerca.

`````

`````{tab} Superiore

L'argomento formale riguarda le proiezioni sugli assi. Supponiamo che l'errore
di validazione dipenda in modo apprezzabile solo da un piccolo sottoinsieme
delle $d$ dimensioni (la cosiddetta *low effective dimensionality*). Allora una
griglia di $N$ punti proietta su ciascun asse appena $N^{1/d}$ valori distinti,
mentre $N$ punti casuali ne proiettano $N$ {cite}`bergstra2012random`.

Un secondo argomento, valido in qualunque dimensione, è un semplice calcolo sul
volume. Se esiste una regione «buona» che occupa il 5% del volume dello spazio
di ricerca, la probabilità che $N$ estrazioni indipendenti la manchino tutte è
$(1-0{,}05)^N = 0{,}95^N$. La probabilità di centrarla almeno una volta è
quindi il complementare, $1 - 0{,}95^N$, che per $N = 60$ vale $0{,}954$. In
altri termini, [sessanta prove la centrano novantacinque volte su cento, in
qualunque dimensione]{.pt-matita}. Se la regione buona occupa l’1% del
volume, le stesse sessanta prove la centrano con probabilità
$1 - 0{,}99^{60} = 0{,}453$. Il risultato vale *se* una regione del genere
esiste ed è così ampia: è un'ipotesi sul problema, non una promessa del metodo.

In pratica conta anche la distribuzione da cui si campiona. Per i parametri di
scala si usa la distribuzione **log-uniforme**, cioè uniforme sull'esponente: in
questo modo il learning rate cade tra $10^{-5}$ e $10^{-4}$ con la stessa
probabilità con cui cade tra $10^{-2}$ e $10^{-1}$.

`````

## Tornei a eliminazione: successive halving e Hyperband

Griglia e ricerca casuale dedicano lo stesso budget a ogni candidato. Il budget
si misura in epoche, cioè in passate complete sull'insieme di addestramento
(introdotte nella {doc}`sezione su overfitting e validazione
</MachineLearning/overfitting-validazione>`). Un addestramento completo ne
richiede spesso decine o centinaia, e il costo di una ricerca è la somma delle
epoche spese su tutti i candidati. Entrambe le strategie concedono il budget
intero anche ai candidati che dopo poche epoche sono già chiaramente scadenti.

I metodi **multi-fidelity**, a più livelli di fedeltà, seguono la logica
opposta: [valutano tutti i candidati con un budget piccolo, per esempio poche
epoche, e concedono un budget maggiore solo ai migliori]{.pt-matita}. La
valutazione breve è una versione poco fedele di quella completa, da cui il
nome, e la selezione ha la forma di un torneo a eliminazione diretta.

Misurato in epoche, un torneo di questo tipo ha una proprietà, mostrata nella
{numref}`fig-torneo-costo-piatto`: ogni turno costa quanto gli altri.

```{figure} ../figures/ogni-turno-costa-uguale.svg
:name: fig-torneo-costo-piatto
:alt: "Cinque righe orizzontali lunghe uguali, una per turno del torneo. La prima è divisa in ottantun celle sottilissime, ed è etichettata ottantuno candidate con una epoca a testa; la seconda in ventisette celle tre volte più larghe, con tre epoche a testa; la terza in nove celle, con nove epoche; la quarta in tre celle, con ventisette epoche; l'ultima è un blocco solo, in terracotta, con ottantuno epoche. A destra di ogni riga il prodotto, che vale ottantuno tutte e cinque le volte. Sotto, la somma: cinque turni da ottantuno fanno quattrocentocinque epoche in tutto."
:width: 92%

Cinque turni, rappresentati da cinque righe della stessa lunghezza. Da un turno
al successivo le celle diventano meno numerose e più larghe, e la lunghezza
della riga, che è il costo del turno, resta la stessa. In tutto si spendono
quattrocentocinque epoche.
```

`````{tab} Elementare

Un torneo di tennis non fa giocare cento partite a ogni iscritto: a ciascuno fa
giocare *una* partita, e solo chi vince prosegue. Il **successive halving** fa
lo stesso con le combinazioni di manopole. Ad esempio, parti con 81 candidate e
concedi a ciascuna una sola epoca di addestramento; le 27 migliori ne ricevono
tre, le 9 migliori nove, le 3 migliori ventisette, e la finalista arriva a 81.

Il nome significa «dimezzamenti successivi», perché la prima versione del
metodo, a ogni turno, scartava metà delle candidate. Quante candidate passino
al turno successivo è a sua volta una manopola da regolare, e la scelta più
comune è quella dell'esempio: una su tre.

Ogni turno costa quanto gli altri, perché da un turno al successivo le
candidate rimaste si riducono a un terzo e le epoche concesse a ciascuna si
triplicano:
$81 \times 1$, poi $27 \times 3$, poi $9 \times 9$, poi $3 \times 27$, infine
$1 \times 81$. Sono 81 epoche per turno, e poiché i turni sono cinque il totale
è di 405 epoche. Addestrare fino in fondo tutte e 81 le candidate ne
richiederebbe $81 \times 81 = 6\,561$, sedici volte tanto.

Il torneo ha però un rischio, e nel tennis lo si vede bene: una giocatrice che
ha bisogno di un set per scaldarsi perde il primo turno e torna a casa, anche se
sulla lunga distanza avrebbe battuto tutte le altre. Alcune combinazioni di
manopole si comportano allo stesso modo: partono piano e finirebbero forte, come
un motore "diesel", e un primo turno di una sola epoca le elimina proprio per
questo.

**Hyperband** si protegge da questo rischio senza dover sapere in anticipo
quali regole convengano: organizza più tornei con regole diverse, alcuni
spietati, con moltissimi iscritti e un primo turno brevissimo, altri clementi,
con pochi iscritti e molto tempo per ciascuno fin dall'inizio. Il costo è di
qualche torneo invece di uno solo, ma il vincitore che se ne ottiene è vicino a
quello del torneo che, col senno di poi, sarebbe stato il migliore.

`````

`````{tab} Superiore

Karnin, Koren e Somekh (ICML 2013) {cite}`karnin2013almost` introdussero il
**successive halving** per il bandit stocastico a pura esplorazione. Jamieson e
Talwalkar {cite}`jamieson2016non` lo applicarono agli iperparametri senza
modificarlo, e ne riformularono l'analisi per il caso non stocastico, in cui i
punteggi parziali non sono più estrazioni da una distribuzione. La forma con un
fattore di eliminazione qualsiasi, invece della sola metà, si deve a Hyperband
{cite}`li2018hyperband`, ed è quella che adottiamo qui.

Consideriamo un fattore di eliminazione $\eta$, tipicamente pari a 3 (la lettera
è quella dell'articolo di Hyperband, e qui non indica il learning rate). Date
$n$ configurazioni, ciascuna con un budget iniziale $r$ (in epoche, o come
frazione del dataset), a ogni round si conserva la frazione $1/\eta$ delle
migliori e si moltiplica per $\eta$ il budget di ciascuna. I round sono
$\lfloor \log_\eta n \rfloor + 1$, e ognuno costa circa $n \cdot r$. Ad
esempio, per $n=81$, $r=1$ e $\eta=3$ si spendono 405 epoche-modello, contro le
$81 \times 81 = 6\,561$ della valutazione completa.

L'analisi formula il problema come *best-arm identification* in un bandit non
stocastico, la famiglia di problemi della {doc}`sezione sui banditi
</ReinforcementLearning/banditi>`: ogni configurazione è una leva, e
addestrarla per un'epoca equivale a tirarla una volta. Perché l'analisi regga
basta che le classifiche parziali siano abbastanza indicative di quelle finali.
L'ipotesi però è fragile, perché una configurazione a convergenza lenta viene
eliminata nei primi round.

Hyperband {cite}`li2018hyperband` aggira il dilemma fra provare molte
configurazioni e dare molto budget a ciascuna. Sia $R$ il budget massimo per
configurazione e sia $s_{\max} = \lfloor \log_\eta R \rfloor$: il metodo esegue
$s_{\max}+1$ istanze di successive halving, dette *bracket*. I bracket vanno dal
più aggressivo, con $\sim \eta^{s_{\max}}$ configurazioni e budget iniziale
$R/\eta^{s_{\max}}$, al più conservativo, con poche configurazioni a budget
pieno. La garanzia teorica riguarda il budget: per trovare una configurazione
buona quanto quella del bracket che, a posteriori, sarebbe stato il migliore,
Hyperband richiede un budget più grande al più di fattori logaritmici.

`````

L’*early stopping* (arresto anticipato), che la sezione
sull’{doc}`addestramento in PyTorch </PyTorch/addestramento>` mette in
pratica, è il caso limite di questa idea: un torneo con un solo iscritto, che
si ritira quando il punteggio di validazione smette di migliorare.

Il successive halving è **sincrono**: per decidere quali prove passano il
turno, aspetta che siano finite tutte le prove di quel turno. Su una sola
macchina questo non cambia niente, ma su cento macchine novantanove restano
ferme ad aspettare la più lenta.

La versione **asincrona**, ASHA {cite}`li2020system`, elimina questa attesa
cambiando il criterio di promozione. Invece di chiedere a una prova «sei fra le
migliori tre di nove?», domanda a cui si può rispondere solo a turno completo,
le chiede «rispetto alle prove già finite, sei nel primo terzo?». Una prova che
supera il controllo viene così promossa subito, e la macchina che si libera
passa al lavoro successivo. Lo svantaggio è che si decide con informazioni
incomplete, e si può promuovere una prova che un confronto completo avrebbe
scartato.

## Cercare con giudizio: l'ottimizzazione bayesiana

Griglia, ricerca casuale e tornei hanno in comune un ultimo difetto, il più
profondo: le combinazioni da provare si scelgono ignorando ciò che le prove
precedenti hanno scoperto. I tornei usano i punteggi per decidere quali
candidati promuovere, ma non per scegliere dove cercare. Supponiamo,
ad esempio, che dieci esperimenti abbiano già mostrato che con un passo troppo
lungo l'errore, invece di scendere, cresce senza controllo. L'undicesima prova,
estratta a caso, può ripetere la stessa scelta sbagliata. Quando l'errore
cresce in questo modo si dice che il modello *diverge*: rimbalza da un fianco
all'altro della valle e se ne allontana.

L’**ottimizzazione bayesiana** (*Bayesian optimization*)
{cite}`snoek2012practical` affronta invece la ricerca degli iperparametri come
un altro problema di apprendimento: impara a prevedere *quale punteggio darà
una combinazione di iperparametri prima di provarla*, e usa questa previsione
per decidere quale combinazione provare. Entrano così in gioco due modelli: il
modello da addestrare e un secondo modello, che studia il primo dall'esterno.
L'aggettivo «bayesiana», che viene dal nome del reverendo Thomas Bayes, si
riferisce al modo in cui il secondo modello aggiorna le proprie convinzioni
ogni volta che arriva il risultato di una prova nuova.

`````{tab} Elementare

Un geologo che cerca l'acqua ha già scavato tre pozzi: dove scavare il quarto?
Non lo sceglie a caso: ogni trivellazione costa cara, e lui può permettersene
poche. Prima di scegliere, allora, disegna una mappa con ciò che ha scoperto
(«qui l'acqua c'era a dieci metri, là il terreno era secco») e lascia in bianco
le zone in cui non sa ancora nulla.

Il quarto pozzo va scavato dove la *promessa* è massima: in parte dove la mappa
indica acqua (sfruttare ciò che sa), in parte dove la mappa è bianca (esplorare
ciò che ignora). Trovare quel punto sulla carta richiede qualche ora di lavoro
a matita, e il geologo esamina tutta la carta prima di montare la sonda.

L'ottimizzazione bayesiana procede allo stesso modo: [dopo ogni addestramento
aggiorna la sua mappa del punteggio e sceglie la combinazione
successiva]{.pt-matita}, chiedendosi *di quanto mi aspetto di battere il mio
record, se provo qui?* La risposta a questa domanda si chiama **miglioramento
atteso** (*expected improvement*), e da sola tiene conto di entrambe le
esigenze, sfruttare ed esplorare.

Un pozzo peggiore del migliore già scavato non conta come una perdita: nel
calcolo vale zero, perché il record resta quello di prima. Per questo il
miglioramento atteso è alto dove la mappa promette bene, ma anche dove la mappa
è bianca, perché lì il record potrebbe essere battuto di molto. È basso, quasi
zero, dove il terreno è già stato scavato e si è rivelato secco: lì non
c'è più niente da scoprire né da sperare, e il metodo smette di cercare in quel
punto senza che nessuno debba dirglielo.

La mappa, però, resta una scommessa, e sul campo se ne vedono i limiti. Il
primo è che si scava un pozzo alla volta, perché la carta si aggiorna solo
quando si sa se un pozzo ha trovato l'acqua: se dieci squadre partono insieme,
nove scavano seguendo una carta vecchia.

Il secondo limite è che il geologo disegna la mappa supponendo che il
sottosuolo cambi gradualmente da un punto a quello vicino. Se sotto c'è una
faglia, a due passi dal pozzo buono il terreno è secco, e la carta continuerà a
promettere acqua dove non ce n'è.

`````

`````{tab} Superiore

Il metodo ha due componenti. Il **modello surrogato** (*surrogate model*) è una
distribuzione di probabilità, aggiornata dopo ogni osservazione, sulla funzione
ignota $f(\boldsymbol{\lambda})$, cioè l'errore di validazione della
configurazione $\boldsymbol{\lambda}$. Il surrogato standard è il processo
gaussiano {cite}`rasmussen2006gaussian`, che per ogni $\boldsymbol{\lambda}$
fornisce una media $\mu(\boldsymbol{\lambda})$ e una deviazione standard
$\sigma(\boldsymbol{\lambda})$, cioè la stima e la sua incertezza; la
{doc}`sezione sui processi gaussiani <processi-gaussiani>` lo tratta per
esteso. La **funzione di acquisizione** (*acquisition function*) traduce stima
e incertezza in una decisione; la più usata è l’*expected improvement*:

$$
\mathrm{EI}(\boldsymbol{\lambda}) = \mathbb{E}\big[\max\big(0,\; f_{\min} - f(\boldsymbol{\lambda})\big)\big],
$$

dove $f_{\min}$ è l'errore più basso osservato finora e il valore atteso è
calcolato rispetto alla distribuzione del surrogato. Se il surrogato è
gaussiano, il valore atteso ha una forma chiusa:

$$
\mathrm{EI}(\boldsymbol{\lambda}) = \sigma(\boldsymbol{\lambda})\,
\big(\gamma\,\Phi(\gamma) + \varphi(\gamma)\big),
\qquad
\gamma = \frac{f_{\min} - \mu(\boldsymbol{\lambda})}{\sigma(\boldsymbol{\lambda})},
$$

dove $\gamma$ misura di quanto la media prevista $\mu(\boldsymbol{\lambda})$
scende sotto l'errore più basso osservato, in deviazioni standard del surrogato
(è negativo se la media prevista è peggiore di $f_{\min}$), e $\Phi$ e $\varphi$
sono la funzione di ripartizione e la densità della normale standard. Questo
simbolo non ha niente a che vedere con il $\gamma$ del kernel RBF della
{doc}`sezione sul kernel trick <svm-kernel>`, che usa la stessa lettera con un
altro significato. Osserviamo che [la formula premia sia
$\mu(\boldsymbol{\lambda})$ basso (sfruttamento) sia
$\sigma(\boldsymbol{\lambda})$ alto (esplorazione)]{.pt-matita}. La prova
successiva è $\boldsymbol{\lambda}_{\text{next}} =
\arg\max_{\boldsymbol{\lambda}} \mathrm{EI}(\boldsymbol{\lambda})$: anche
questa è un'ottimizzazione, ma si svolge sul surrogato, che risponde in
millisecondi.

Il metodo ha anche dei limiti. È essenzialmente sequenziale, perché ogni scelta
attende l'esito della precedente. Dipende dalle ipotesi del surrogato, a
cominciare dalla scelta del kernel. Infine il surrogato stesso è costoso:
l'inferenza esatta di un processo gaussiano su $n$ prove richiede un tempo
$O(n^3)$, trascurabile con qualche centinaio di prove ma proibitivo con decine
di migliaia.

Per questo in pratica il surrogato più diffuso è un altro, il *Tree-structured
Parzen Estimator* (TPE) {cite}`bergstra2011algorithms`, che è il campionatore
predefinito di Optuna. Il TPE divide le prove in buone e cattive secondo un
quantile del punteggio, stima la densità delle configurazioni in ciascuno dei
due gruppi, $p_{\text{buone}}(\boldsymbol{\lambda})$ e
$p_{\text{cattive}}(\boldsymbol{\lambda})$, e propone la configurazione che
massimizza il loro rapporto. Sotto il modello del TPE questa scelta coincide
con quella che massimizza l'expected improvement. Il metodo si adatta inoltre
con naturalezza a spazi misti di variabili continue, intere e categoriche, nei
quali un kernel è difficile da definire.

`````

## Alla prova del codice

scikit-learn offre le due strategie di base con la stessa interfaccia:
`GridSearchCV` e `RandomizedSearchCV` racchiudono in un solo oggetto il ciclo
«prova una combinazione, valutala in cross-validation, tieni la migliore», e lo
ripetono da soli. Li proviamo su un classificatore SVC, cioè una *support vector
machine*, che qui usiamo come una scatola nera: ci basta sapere che ha due
iperparametri delicati, `C` e `gamma`.

Sono entrambi **parametri di scala**, cioè parametri per cui conta l'ordine di
grandezza e non la differenza fra un valore e l'altro. Ad esempio, fra
$0{,}001$ e $0{,}01$ c'è lo stesso salto che fra $1$ e $10$, mentre fra $1$ e
$1{,}5$ non c'è quasi differenza. Per questo i valori da provare si ottengono
moltiplicando ogni volta per dieci, invece che sommando una costante. Il
dataset è quello delle cifre manoscritte incluso in scikit-learn.

```python
from scipy.stats import loguniform
from sklearn.datasets import load_digits
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     train_test_split)
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)   # il test resta nel cassetto

# Grid search: 4 x 4 = 16 combinazioni, x 5 blocchi di CV = 80 addestramenti
# (piu' il riaddestramento finale sul training intero, che sklearn fa da se')
griglia = {"C": [0.1, 1, 10, 100],
           "gamma": [1e-4, 1e-3, 1e-2, 1e-1]}
ricerca_griglia = GridSearchCV(SVC(), griglia, cv=5, n_jobs=-1)
ricerca_griglia.fit(X_train, y_train)
print(ricerca_griglia.best_params_, round(ricerca_griglia.best_score_, 3))

# Random search: 20 estrazioni log-uniformi (uniformi sull'esponente)
distribuzioni = {"C": loguniform(1e-2, 1e3),
                 "gamma": loguniform(1e-5, 1e0)}
ricerca_casuale = RandomizedSearchCV(SVC(), distribuzioni, n_iter=20,
                                     cv=5, random_state=42, n_jobs=-1)
ricerca_casuale.fit(X_train, y_train)
print(ricerca_casuale.best_params_, round(ricerca_casuale.best_score_, 3))

# quanto distano i due punteggi, contro quanto ballano fra un blocco e l'altro
for nome, ricerca in [("griglia", ricerca_griglia), ("caso", ricerca_casuale)]:
    i = ricerca.best_index_
    ballo = ricerca.cv_results_["std_test_score"][i]
    print(f"{nome}: {ricerca.best_score_:.4f} ± {ballo:.4f}")

# il test si apre una sola volta, alla fine
print(ricerca_casuale.score(X_test, y_test))
```

```text
{'C': 10, 'gamma': 0.001} 0.99
{'C': np.float64(26.373339933815235), 'gamma': np.float64(0.0015876781526923994)} 0.989
griglia: 0.9896 ± 0.0038
caso: 0.9889 ± 0.0051
0.9888888888888889
```

La griglia risulta avanti di poco: $0{,}9896$ con ottanta addestramenti, contro
$0{,}9889$ con cento. Lo scarto è di sette decimillesimi, meno di quanto
ciascun punteggio oscilla passando da un blocco di dati all'altro. Per questo
il codice stampa anche l'oscillazione: senza di essa, un pareggio verrebbe letto
come una vittoria. Il pareggio era atteso, perché [la ricerca casuale guadagna
dove gli iperparametri sono tanti e quasi tutti ininfluenti]{.pt-matita},
mentre qui sono due e contano entrambi.

La distribuzione `loguniform` estrae a caso l'esponente e non il valore, e si
usa ogni volta che si sceglie un learning rate. Invece di estrarre un numero fra
$0{,}00001$ e $1$, che nel $99\%$ dei casi supererebbe $0{,}01$, si estrae un
numero fra $-5$ e $0$, ad esempio $-3{,}2$, e si usa $10^{-3{,}2}$. In questo
modo ogni ordine di grandezza ha la stessa probabilità degli altri.

scikit-learn implementa anche il successive halving, con `HalvingGridSearchCV`
e `HalvingRandomSearchCV`, ancora dichiarati sperimentali. Per
l'ottimizzazione bayesiana e per le versioni moderne dei tornei la libreria di
riferimento è Optuna: lo spazio di ricerca si descrive direttamente nel codice,
e le prove peggiori si interrompono mentre sono ancora in corso.

### Un iperparametro alla volta: la curva di validazione

Prima di cercare in più dimensioni si può osservare una dimensione sola. La
**curva di validazione** (*validation curve*) riporta il punteggio sugli esempi
di addestramento e quello di validazione al variare di un solo iperparametro,
con tutti gli altri fissati. È simile alle {doc}`curve di apprendimento
</MachineLearning/overfitting-validazione>`, che però sull'asse orizzontale
hanno il numero di esempi. Le due curve rispondono quindi a domande diverse:
quella di apprendimento dice se servono più dati, quella di validazione quale
valore dare all'iperparametro.

`````{tab} Elementare

Gira la manopola dal minimo al massimo, e a ogni posizione segna due voti:
quello sugli esempi di studio e quello sugli esempi di prova (non su quelli
d'esame, che restano chiusi).

Il grafico che ne risulta mostra da che parte si sbaglia. Dove entrambi i voti
sono bassi, il modello è troppo rigido per il problema, e sbaglia anche sugli
esempi che ha studiato. Dove il voto di studio è pieno e quello di prova crolla,
il modello sta imparando a memoria. In mezzo c'è la posizione giusta, quella
con il voto di prova più alto, e la distanza fra i due voti indica quanto il
modello è vicino a imparare a memoria.

Il limite sta nel tenere fermo tutto il resto. Le manopole non sono
indipendenti: la posizione migliore di una dipende da dove stanno le altre, e
[girandole una alla volta si trova la posizione migliore di una fetta, non di
tutto lo spazio]{.pt-matita}. Per questo la curva serve a capire, e la ricerca
a scegliere. Anche scegliere guardando il grafico, del resto, è una piccola
ricerca: il voto di prova della posizione scelta è ottimista, come quello della
vincitrice di una ricerca, per la ragione spiegata nell'avvertenza
sull'ottimismo della scelta.

`````

`````{tab} Superiore

Fissate tutte le coordinate della configurazione tranne una, $\lambda_j$, la
curva di validazione riporta $\hat{E}_{\text{train}}(\lambda_j)$ e
$\hat{E}_{\text{val}}(\lambda_j)$, stimati in cross-validation. La curva di
apprendimento riporta invece gli stessi due errori in funzione della dimensione
$m$ del training set, a configurazione fissata.

Nella regione di bias alto i due errori sono entrambi alti e vicini; in quella
di varianza alta l'errore di addestramento è piccolo e il divario fra i due è
grande. Il minimo di $\hat{E}_{\text{val}}$ è il compromesso della curva a U,
visto lungo l'asse di un solo iperparametro. In scikit-learn la si calcola con
`validation_curve`, che per impostazione predefinita riporta il punteggio del
modello e non l'errore. Per un classificatore il punteggio è l'accuratezza,
cioè $1 - \hat{E}$ con la perdita 0-1, e il compromesso diventa quindi un
massimo.

La curva ha due limiti. Anzitutto [è una sezione dello spazio degli
iperparametri, condizionata ai valori fissati degli altri, e quindi non vede le
interazioni]{.pt-matita}: ad esempio, il $\gamma$ migliore di una SVM dipende
da $C$. Inoltre scegliere $\lambda_j$ guardando la curva consuma la validazione
come qualunque ricerca, e porta con sé l'ottimismo della vincitrice, che le
avvertenze sull'ottimismo della scelta misurano.

`````

Facciamo variare il `gamma` della stessa SVM sulle cifre manoscritte, da
$10^{-6}$ a $10^{-1}$, tenendo `C` fisso a $10$, e per ogni valore stampiamo
l'accuratezza media dei cinque blocchi, sugli esempi di addestramento e su
quelli di validazione.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, validation_curve
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
valori = np.logspace(-6, -1, 6)                 # una manopola sola: gamma, da 0,000001 a 0,1
blocchi = StratifiedKFold(5, shuffle=True, random_state=0)   # blocchi rimescolati, come nella ricerca
addestramento, validazione = validation_curve(SVC(C=10), X, y, param_name="gamma",
                                              param_range=valori, cv=blocchi)
for g, a, v in zip(valori, addestramento.mean(axis=1), validazione.mean(axis=1)):
    print(f"gamma {g:.0e}: addestramento {a:.3f}, validazione {v:.3f}")
```

```text
gamma 1e-06: addestramento 0.914, validazione 0.908
gamma 1e-05: addestramento 0.979, validazione 0.969
gamma 1e-04: addestramento 0.997, validazione 0.986
gamma 1e-03: addestramento 1.000, validazione 0.988
gamma 1e-02: addestramento 1.000, validazione 0.840
gamma 1e-01: addestramento 1.000, validazione 0.106
```

Con `gamma` piccolo il modello è troppo rigido: ottiene $0{,}914$ sugli esempi
di addestramento e $0{,}908$ in validazione, due punteggi vicini e bassi. Al
crescere di questo valore entrambi i punteggi aumentano fino a $10^{-3}$, dove
la validazione raggiunge il massimo, $0{,}988$, mentre sugli esempi di
addestramento il punteggio è già perfetto. Si noti che è lo stesso valore
scelto dalla griglia, e che il punteggio è in linea con il suo $0{,}9896$.

Oltre questo valore l'addestramento resta a $1{,}000$, mentre la validazione
crolla prima a $0{,}840$ e poi a $0{,}106$, quasi il punteggio di chi tira a
indovinare fra dieci cifre. Il modello tratta ogni esempio di addestramento
come un'isola, separata da tutti gli altri: li ricorda uno per uno, e non
riconosce più niente che non abbia già visto.

## Tre avvertenze: costo, riproducibilità e ottimismo della scelta

La prima avvertenza riguarda il costo. Se ogni combinazione si giudica in
cross-validation su cinque blocchi, non costa un addestramento ma cinque.
Questo fattore dipende dal modo di giudicare, non dal modo di cercare, e quindi
nessun algoritmo di ricerca lo elimina: lo elimina, semmai, la scelta di
giudicare su un'unica validazione, come si è fatto contando le
quattrocentocinque epoche del torneo.

Griglia e ricerca casuale hanno almeno il vantaggio di distribuirsi senza
sforzo su molte macchine. L'ottimizzazione bayesiana no, perché è costruita per
scegliere la prova successiva dopo aver visto l'esito della precedente.
Esistono varianti che lanciano le prove a gruppi (già Snoek e colleghi ne
proponevano una {cite}`snoek2012practical`), ma ogni prova, presa da sola,
rende meno.

La seconda avvertenza riguarda la riproducibilità. Un computer non sa estrarre
numeri davvero a caso: produce numeri che *sembrano* casuali a partire da un
numero iniziale, detto **seme** (in inglese *seed*; in scikit-learn è il
parametro `random_state`).

Con lo stesso seme, le stesse versioni delle librerie e la stessa macchina, la
sequenza dei numeri «a caso» è sempre la stessa, e con essa il risultato. Fra
versioni o processori diversi, però, le ultime cifre possono cambiare, perché
anche l'ordine delle somme in virgola mobile dipende dall'hardware: per questo,
insieme al seme, si dichiarano le versioni. Se il seme non è fissato l'esito
cambia a ogni esecuzione, e allora nessuno può ripetere il tuo esperimento,
nemmeno tu.

Alla stessa famiglia appartiene un'altra dimenticanza. Affermare che «il metodo
A batte il metodo B» senza dichiarare in quale intervallo si è cercato e quante
prove si sono fatte ha il valore di un aneddoto, non di un confronto: con un
altro intervallo o un altro numero di prove il verdetto, anche a parità di
tempo, può capovolgersi.

La terza avvertenza riguarda l'ottimismo della scelta, cioè la tendenza del
punteggio della configurazione vincente a sopravvalutarne la qualità.

`````{tab} Elementare

Se mille persone lanciano una moneta dieci volte ciascuna, una decina di loro
otterrà nove teste. Nessuna di queste dieci persone ha un dono particolare: sono
semplicemente le più fortunate fra mille.

Lo stesso vale per le configurazioni. Il punteggio di validazione della
vincitrice di una ricerca con centinaia di prove è in parte merito e in parte
fortuna, e per questo tende a essere troppo ottimista. Più a lungo cerchi, più
il validation set si consuma, proprio come si consumerebbe il test set se lo
sbirciassi dopo aver giurato di non farlo. Il rimedio è quello di sempre: il
numero da raccontare al mondo si misura una sola volta, alla fine, sul test
rimasto intatto.

Due accorgimenti aiutano. Il primo costa poco: riportare, accanto al punteggio
della vincitrice, quanto quel punteggio varia da uno all'altro dei cinque
blocchi. Un primo posto conquistato per un soffio, con cinque punteggi molto
diversi fra loro, è dovuto al rumore.

Il secondo costa di più, e serve quando si vuole giudicare il modo di scegliere,
non la singola configurazione. La ricerca si rifà da capo cinque volte, su
cinque porzioni diverse dei dati, e ogni vincitrice si misura sulla porzione
che la sua ricerca non ha mai visto. In questo caso il costo si moltiplica: la
ricerca intera, con tutte le sue combinazioni e i cinque assaggi di ciascuna,
va ripetuta per ognuna delle cinque porzioni, e le $3\,125$ tazzine della
macchina del caffè diventano $15\,625$.

`````

`````{tab} Superiore

Sia $\hat{v}_i$ il punteggio di validazione della configurazione
$\boldsymbol{\lambda}_i$, e supponiamo che sia una stima corretta del punteggio
vero $v_i$, cioè che $\mathbb{E}[\hat{v}_i] = v_i$. Poiché
$\max_i \hat{v}_i \ge \hat{v}_k$ per ogni $k$, passando ai valori attesi si
ottiene

$$
\mathbb{E}\Big[\max_{i \le N} \hat{v}_i\Big] \;\ge\; \max_{i \le N} v_i ,
$$

cioè il punteggio della vincitrice è ottimista in media anche se nessuna stima,
presa da sola, lo è: selezionando la migliore si eredita anche il suo errore di
stima favorevole. Aggiungere configurazioni non può abbassare il membro di
sinistra, quindi, a parità di vero massimo, la distorsione non diminuisce al
crescere di $N$. In altri termini, una ricerca abbastanza lunga fa overfitting
*sul validation set* {cite}`cawley2010overfitting`.

Si può stimare anche l'ordine di grandezza dell'ottimismo. Se le stime sono
limitate o sub-gaussiane, la disuguaglianza dell'unione dà per lo scarto un
limite superiore che cresce come $\sqrt{\log N}$ nel numero $N$ di
configurazioni confrontate, come mostra la {doc}`sezione sulla concentrazione
</Matematica/concentrazione>`.

Per difendersene si riserva il test a un'unica valutazione finale e si
riportano media e deviazione standard sui fold, non il solo massimo. Nei
confronti metodologici si usa inoltre la **nested cross-validation**
(cross-validation annidata): un anello esterno fornisce la stima onesta
dell'errore, un anello interno seleziona gli iperparametri. Il costo, che va
accettato, è il prodotto dei costi dei due anelli.

`````

L'ottimismo si misura facilmente nei casi in cui la risposta è già nota, come
nella prova di Varma e Simon {cite}`varma2006bias`, che qui rifacciamo in
piccolo. Costruiamo dieci archivi di puro rumore, sui quali nessun modello può
fare meglio del $50\%$, e su ciascuno proviamo trenta configurazioni della
SVM. Poi ripetiamo la stessa ricerca dentro ognuno dei cinque blocchi di una
cross-validation esterna, e misuriamo ogni vincitrice sul blocco che la sua
ricerca non ha visto.

```python
import numpy as np
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from sklearn.svm import SVC

vincitrici, annidate = [], []
for seme in range(10):                          # dieci archivi di rumore puro
    rng = np.random.default_rng(seme)
    X = rng.normal(size=(200, 20))
    y = rng.integers(0, 2, 200)                 # etichette a caso: il meglio possibile è 0,5
    ricerca = RandomizedSearchCV(SVC(), {"C": loguniform(1e-2, 1e3), "gamma": loguniform(1e-4, 1e1)},
                                 n_iter=30, cv=5, random_state=0)
    vincitrici.append(ricerca.fit(X, y).best_score_)             # il voto della vincitrice
    annidate.append(cross_val_score(ricerca, X, y, cv=5).mean())  # la ricerca rifatta dentro ogni blocco
print(f"voto della vincitrice, in media: {np.mean(vincitrici):.4f} (sempre sopra 0,5: {min(vincitrici) > 0.5})")
errore_standard = np.std(annidate, ddof=1) / np.sqrt(len(annidate))
print(f"stima annidata, in media: {np.mean(annidate):.4f} (errore standard {errore_standard:.3f})")
```

```text
voto della vincitrice, in media: 0.5695 (sempre sopra 0,5: True)
stima annidata, in media: 0.5160 (errore standard 0.014)
```

Il voto della vincitrice è sopra il caso in tutti e dieci gli archivi, e in
media vale $0{,}5695$, quasi sette punti oltre un limite che nessun modello può
superare: quel vantaggio viene dalla ricerca, non dal modello. La stima
annidata scende invece a $0{,}5160$, con un errore standard di $0{,}014$. Il
valore sta poco più di un errore standard sopra il caso, ed è quindi
compatibile con il caso: lo scarto che resta è rumore di stima su archivi di
duecento righe.

In definitiva, [una ricerca degli iperparametri è essa stessa un addestramento,
e come ogni addestramento può adattarsi ai dati che ha visto]{.pt-matita}. Se
si dichiarano lo spazio di ricerca, il budget e i semi, e si tiene chiuso il
test fino all'ultimo, la ricerca diventa una procedura il cui risultato altri
possono ripetere e controllare. È questa la parte di metodo che mancava
all'alchimia di cui parlava Rahimi.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un iperparametro è una manopola che regoliamo noi prima dell'addestramento,
  e che l'addestramento non modifica. Il suo valore si sceglie provando, e lo
  si giudica sui dati di prova, mai su quelli d'esame.
- Provare tutte le combinazioni è l'idea più ovvia e la meno praticabile: la
  macchina del caffè con quattro manopole a cinque livelli richiede 3 125
  assaggi, e ogni manopola in più *moltiplica* il numero delle prove.
- Provare le combinazioni a caso conviene quando contano poche manopole, la
  situazione più comune negli esperimenti di Bergstra e Bengio. Se conta una
  sola manopola (la sintonia, non il volume), nove tentativi a caso provano
  nove sintonie diverse, mentre nove tentativi disposti in griglia ne provano
  tre.
- I tornei a eliminazione concedono a tutte le candidate un addestramento
  breve, e uno lungo soltanto alle migliori: il tempo si spende dove serve. Il
  rischio è eliminare le combinazioni «diesel», che partono piano e
  finirebbero forte.
- L'ottimizzazione bayesiana impara dalle prove già fatte, come il geologo che
  sceglie dove scavare il prossimo pozzo: in parte dove la mappa promette bene,
  in parte dove è ancora bianca.
- Il punteggio della vincitrice è troppo ottimista: fra mille persone che
  lanciano una moneta, qualcuna ottiene nove teste per pura fortuna. Il numero
  da raccontare al mondo si misura una volta sola, alla fine, sui dati d'esame
  rimasti intatti. Su dati di puro rumore la vincitrice di trenta prove sembra
  brava, ma rifacendo la ricerca dentro ogni blocco il voto torna quello del
  caso.
- La curva di validazione mostra l'effetto di una manopola alla volta: dove i
  due voti sono bassi il modello è troppo rigido; dove quello di studio è pieno
  e quello di prova crolla, impara a memoria; in mezzo c'è la posizione giusta.
- Il seme fissa i numeri «a caso» e rende l'esperimento ripetibile: va
  dichiarato, insieme alle versioni delle librerie.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Di norma gli iperparametri non si apprendono con il gradiente: si cercano, e
  si valutano sul validation set o in cross-validation, mai sul test.
- La grid search è esaustiva ma ha un costo esponenziale nel numero di
  iperparametri: è ragionevole solo con una o due dimensioni.
- A parità di prove, la random search esplora più valori di ciascuna
  dimensione, e prevale quando contano pochi iperparametri
  {cite}`bergstra2012random`. I parametri di scala si campionano in
  log-uniforme.
- Successive halving e Hyperband sono tornei a eliminazione, che danno poco
  budget a molte configurazioni e molto budget a poche
  {cite}`karnin2013almost,jamieson2016non,li2018hyperband`.
- L’ottimizzazione bayesiana impara dalle prove passate mediante un modello
  surrogato (tipicamente un processo gaussiano) e una funzione di acquisizione
  {cite}`snoek2012practical`.
- Il punteggio della vincitrice è ottimista in media anche quando ogni stima è
  corretta, $\mathbb{E}[\max_i \hat{v}_i] \ge \max_i v_i$. Il numero finale
  viene solo dal test intatto, con i semi fissati e lo spazio e il budget
  dichiarati. La nested CV misura la procedura di scelta, e su rumore puro
  riporta il voto al livello del caso.
- La curva di validazione riporta $\hat{E}_{\text{train}}$ e
  $\hat{E}_{\text{val}}$ in funzione di un iperparametro, a parità degli altri
  (la curva di apprendimento li riporta in funzione di $m$). È una sezione
  condizionata dello spazio, e non vede le interazioni.
```

`````
