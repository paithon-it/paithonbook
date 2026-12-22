---
titolo_ricerca: "JEPA: predire nello spazio delle idee"
descrizione: "Perché non predire i pixel: l'architettura JEPA di LeCun, da
  I-JEPA a V-JEPA e V-JEPA 2, il ritorno del collasso e una mini-JEPA in
  PyTorch."
---
# La via di LeCun: predire nello spazio delle idee

Il programma di ricerca di LeCun ha una data precisa. Il 27 giugno 2022 Yann
LeCun pubblica su OpenReview, la piattaforma su cui di solito si caricano gli
articoli in attesa di revisione, un documento di 62 pagine intitolato *A Path
Towards Autonomous Machine Intelligence* {cite}`lecun2022path`. Già il
sottotitolo è insolito, «versione 0.9.2», come quello di un software non ancora
finito. Il testo non riporta risultati, ma espone l'idea dell'autore su come
costruire macchine intelligenti: è un documento programmatico (*position
paper*), e dichiara apertamente di essere una bozza. In un'epoca in cui si
tende a mostrare solo ciò che già funziona, un vincitore del premio Turing
sottopone così il proprio programma alle obiezioni di tutti.

Al suo interno c'è il disegno di una macchina autonoma, composta da sei moduli
che si scambiano informazioni. La percezione stima lo stato attuale del mondo.
Il world model, che è il cuore del progetto, prevede come il mondo evolverà,
anche quando l'azione che lo modifica è soltanto immaginata. Il modulo di costo
misura quanto la situazione sia sgradita all'agente: una sua parte è fissata da
chi progetta (l'analogo del dolore e del piacere), l'altra si impara, ed è il
*critico*, che prevede quanto costerà ciò che segue. Completano il disegno
l’attore, che propone le azioni, una memoria a breve termine e un
configuratore, che regola gli altri moduli a seconda del compito.

Un agente costruito così ha due modi di agire: di riflesso, quando la
percezione guida direttamente l'azione, oppure dopo aver riflettuto, quando
usa il world model per simulare diverse sequenze di azioni e sceglie quella
con il costo previsto più basso. I due modi sono un'eco della
distinzione fra pensiero veloce e pensiero lento resa celebre da Daniel
Kahneman, che LeCun richiama esplicitamente.

Sei moduli sono molti, e la maggior parte di essi esiste ancora soltanto sulla
carta. Il progetto dipende però da una domanda sola: come si addestra il
world model? LeCun risponde che deve imparare guardando, come fa un neonato.
Il modello riceve enormi quantità di video senza etichette e svolge un solo
esercizio, indovinare ciò che viene dopo; nessuno deve fornirgli la risposta
giusta, perché il futuro, una volta arrivato, si può osservare. Questo è
apprendimento auto-supervisionato, e fin qui non c'è niente di nuovo:
qualcosa di simile facevano già i {doc}`mondi in miniatura
</WorldModels/mondi-in-miniatura>` di Ha e Schmidhuber. Ciò che cambia è
*dove* si fa la previsione.

## Perché non predire i pixel

Già nei mondi in miniatura la previsione non riguardava i pixel dello
schermo, ma i 32 numeri con cui V, la rete che osservava la scena, riassumeva
ciascun fotogramma. Quel riassunto, però, era stato addestrato a ricostruire
i pixel: era tanto migliore quanto più l'immagine ricostruita somigliava
all'originale. LeCun propone di eliminare anche questo legame con i pixel.
Il futuro, osserva, [ha due proprietà per cui provare a disegnarlo è una
pessima idea]{.pt-matita}. È **molteplice**, perché da uno stesso presente
possono seguire molti futuri diversi, tutti plausibili; ed è pieno di
**dettagli irrilevanti**. L'esempio che LeCun usa più spesso è un albero
ripreso in un video: nessun modello potrà mai prevedere la posizione esatta
di ogni foglia mossa dal vento, e soprattutto provarci *non serve a niente*.

`````{tab} Elementare

Un bicchiere è in bilico sul bordo del tavolo. Prevedi in un decimo di
secondo che cadrà e andrà in pezzi, e questa previsione ti basta per
allungare la mano. Prova ora a prevedere invece la *fotografia esatta* della
scena fra due secondi: dove sarà ogni scheggia, come la luce si rifletterà su
ogni frammento, che forma avrà la macchia d'acqua sul pavimento. È
impossibile, ed è anche del tutto inutile, perché nessuna decisione sensata
dipende dalla forma della terza scheggia.

Un modello costretto a prevedere l'immagine pixel per pixel incontra questo
problema due volte. In primo luogo spreca quasi tutta la sua capacità per
imparare dettagli che non contano nulla. In secondo luogo i futuri possibili
sono molti, perché le schegge possono disporsi in mille modi, mentre il
modello deve produrre *una* sola immagine: l'immagine che gli fa commettere
l'errore più piccolo è allora la media di tutti i futuri.

Lo stesso accade con un solo numero. Supponi di dover indovinare un numero
che vale 2 oppure 8 con la stessa probabilità, e di pagare una multa pari al
quadrato dell'errore. Se rispondi 2 perdi in media 18 (zero una volta, 36
l'altra); se rispondi 5, un valore che non esce mai, perdi 9 ogni volta. Con
un'immagine, la media di tutti i futuri è una foto fantasma, sfocata, in cui
mille rotture diverse si sovrappongono.

La proposta di LeCun è di non prevedere la foto, ma il *succo* della scena
(«bicchiere in pezzi sul pavimento, acqua sparsa»), cioè di prevedere nello
**spazio delle idee**. Lì i mille futuri che differiscono nei dettagli
possono diventare un futuro solo, quello che conta, a condizione che
l'addestramento insegni a scartare le schegge e non il bicchiere.

In un caso, però, il succo non basta. Hai allungato la mano: se riesci a
prendere il bicchiere al volo, il succo giusto è «bicchiere salvo», e i due
futuri differiscono nella sostanza, non per una scheggia in più o in meno. Per
questo caso il disegno del 2022 prevede un elemento in più, una variabile che
nessuno osserva e che indica quale dei due esiti si sta descrivendo; si
chiama variabile *latente*, cioè nascosta. Nei sistemi costruiti finora
questa variabile manca, e la risposta resta una sola: anche dove i futuri
sono davvero due, il modello prevede una via di mezzo, soltanto fra due succhi
invece che fra due immagini.

`````

`````{tab} Superiore

Consideriamo un predittore $g$ addestrato a minimizzare l'errore quadratico
$\mathbb{E}\,\lVert \mathbf{y} - g(\mathbf{x}) \rVert^2$ su un futuro
$\mathbf{y}$ intrinsecamente stocastico. L'ottimo è la {doc}`media
condizionata </RetiNeurali/da-dove-viene-la-loss>` $g^*(\mathbf{x}) =
\mathbb{E}[\mathbf{y} \mid \mathbf{x}]$. Quando la distribuzione ha molte mode
distinte, la loro media è un'immagine sfocata che non corrisponde a *nessun*
futuro reale, ed è per questo che la predizione video nello spazio dei pixel
produce immagini fantasma, lattiginose. La proposta di LeCun
{cite}`lecun2022path` è la JEPA (*Joint-Embedding Predictive Architecture*).
Due encoder mappano il contesto e il target nello spazio delle
rappresentazioni, $\mathbf{s}_x = f_\phi(\mathbf{x})$ e $\mathbf{s}_y =
\bar{f}_{\bar{\phi}}(\mathbf{y})$; la barra indica che il secondo encoder è una
copia del primo mantenuta in ritardo, per ragioni che il paragrafo sul ritorno
del collasso chiarisce. Un predictor $g_\theta$ opera interamente in questo
spazio:

$$
E(\mathbf{x}, \mathbf{y}, \mathbf{z}) = \big\lVert\, g_\theta(\mathbf{s}_x, \mathbf{z}) - \mathbf{s}_y \,\big\rVert_2^2,
\qquad
E^\star(\mathbf{x}, \mathbf{y}) = \min_{\mathbf{z}} E(\mathbf{x}, \mathbf{y}, \mathbf{z}),
$$

dove $\mathbf{z}$ è una variabile latente che assorbe la molteplicità dei
futuri, cioè indica quale dei tanti esiti plausibili si è realizzato, e
$\phi$, $\bar{\phi}$, $\theta$ sono i parametri dei due encoder e del
predictor. L'energia della *coppia* è la seconda quantità, $E^\star$: si
sceglie la $\mathbf{z}$ che spiega meglio il futuro osservato, e il valore
minimo così ottenuto misura la compatibilità tra $\mathbf{x}$ e $\mathbf{y}$.
Nel documento del 2022 questa quantità si chiama energia libera e si indica
con $F$; qui quella lettera si evita, perché nella {doc}`sezione
sull'inferenza attiva </WorldModels/inferenza-attiva>` indicherà l'energia
libera variazionale, che misura un'altra cosa. Il legame con il capitolo sui
modelli a energia è stretto: una JEPA è a tutti gli effetti un modello a
energia non normalizzato. La compatibilità tra presente e futuro è l'errore di
predizione nello spazio latente, l'inferenza è la consueta $\arg\min$ (qui il
minimo su $\mathbf{z}$), e la funzione di partizione non serve.

Il $\min_{\mathbf{z}}$ richiede una precisazione: la variabile $\mathbf{z}$
appartiene alla forma generale dello schema proposto nel 2022, non alla
versione poi implementata. I due sistemi costruiti da Meta, I-JEPA per le
immagini e V-JEPA per i video, realizzano il caso senza latente. Il predictor è
deterministico, $g_\theta(\mathbf{s}_x)$, quindi $E^\star(\mathbf{x},
\mathbf{y}) = E(\mathbf{x}, \mathbf{y})$, e non c'è alcun minimo da calcolare,
né durante l'addestramento né in inferenza. L'informazione su «quale futuro»
prevedere, che qui è poca, viene passata al predictor in forma esplicita: sono
i token posizionali che indicano *dove* prevedere, e non una variabile nascosta
da inferire. Negli articoli questa grandezza si chiama comunque $\mathbf{z}$;
la differenza è che la si fornisce al predictor invece di cercarla. Una JEPA
con una vera variabile $\mathbf{z}$, capace di produrre più esiti plausibili
invece di uno solo, resta per ora un programma di ricerca.

La novità di questo schema riguarda l'encoder del target. Poiché $\mathbf{y}$
non va ricostruito ma soltanto *rappresentato*, $\bar{f}$ può legittimamente
scartare informazione, e i gradi di libertà imprevedibili e irrilevanti (le
foglie, i riflessi) possono non arrivare nello spazio in cui si calcola la
loss. L'architettura rende possibile questa selezione, ma non la garantisce:
è l'addestramento a stabilire se l'encoder scarta proprio quei gradi di
libertà e non il segnale utile. Il caso limite, in cui l'encoder scarta
tutto, è il collasso, e contro di esso serve una difesa.

`````

La {numref}`fig-jepa-architettura` mette a confronto i due approcci, uno sopra
l'altro, e ne introduce i termini. Il contesto $\mathbf{x}$ è la parte
dell'input che il modello vede, il target $\mathbf{y}$ (il bersaglio) è la
parte da prevedere. Due encoder ne producono le rappresentazioni, cioè i
vettori $\mathbf{s}_x$ e $\mathbf{s}_y$, e il predictor stima $\mathbf{s}_y$ a
partire da $\mathbf{s}_x$. Un decoder, al contrario, ricostruirebbe l'input
pixel per pixel. Riassunto, embedding e rappresentazione indicano la stessa
cosa, detta in registri diversi, e lo «spazio delle idee» è lo spazio a cui
questi vettori appartengono. Anche *latente* ha spesso questo significato
(«spazio latente»), ma negli articoli indica pure la variabile $\mathbf{z}$
della JEPA, che non riassume niente di ciò che il modello ha visto: sceglie uno
fra i futuri possibili.

```{figure} ../figures/jepa-architettura.svg
:name: fig-jepa-architettura
:alt: "Confronto a due pannelli. Sopra, architettura generativa: dal contesto un decoder generativo disegna ogni pixel del futuro e la loss confronta pixel per pixel la predizione, sfocata, con il futuro reale. Sotto, JEPA: un encoder in teal trasforma il contesto in un embedding, un encoder target tratteggiato e aggiornato per media mobile esponenziale trasforma il target senza ricevere gradiente, e un predictor in terracotta predice l'embedding del target; la loss confronta i due embedding nello spazio delle rappresentazioni."
:width: 100%

Generativa contro JEPA: la prima predice il futuro nei pixel (e deve
indovinare anche l'irrilevante), la seconda lo predice nello spazio delle
rappresentazioni, dove l'irrilevante può restare fuori.
```

Nel pannello A della figura il decoder deve ricostruire ogni singolo pixel, e
la loss lo penalizza anche per ogni foglia che trema. Nel pannello B la
previsione parte dal contesto e arriva al target senza mai uscire dallo
**spazio delle rappresentazioni**, cioè dallo spazio delle idee, dove i
dettagli irrilevanti possono restare esclusi. Lo schema del
pannello B dà il nome a tutta questa linea di ricerca: JEPA,
*Joint-Embedding Predictive Architecture*, cioè architettura predittiva a
rappresentazioni congiunte. La parola *joint*, congiunto, indica che i due
riassunti appartengono allo stesso spazio, e per questo si possono
confrontare.

## Il ritorno del collasso

Il rischio di questo schema è il collasso, già incontrato nella
{doc}`sezione sull'energia come compatibilità
</ModelliEnergia/energia-come-compatibilita>`, cioè un'energia che vale zero
per ogni coppia. [Se la loss misura soltanto la distanza fra la
rappresentazione predetta e quella del bersaglio, ha un minimo
banale]{.pt-matita}: due encoder che producono la stessa sequenza di numeri,
qualunque cosa ricevano in ingresso. Il risultato è una predizione perfetta,
un'energia pari a zero ovunque e rappresentazioni che non distinguono un
gatto da un lampadario. Per le JEPA è il pericolo principale, perché il
bersaglio è prodotto da un encoder i cui parametri dipendono dalla stessa
loss; in un modello generativo, invece, il bersaglio è il dato stesso, che
nessun addestramento può modificare.

Nel documento del 2022 LeCun indica la famiglia di rimedi che preferisce, già
incontrata fra i modelli a energia. Invece di costruire risposte sbagliate da
penalizzare, si impedisce al modello di assegnare a tutti gli input lo stesso
riassunto, ad esempio obbligandolo a tenere quei riassunti diversi fra loro.
Nei sistemi JEPA costruiti da Meta, però, la difesa effettiva è un'altra, più
semplice e più sottile.

Questa difesa ha tre componenti, che non hanno la stessa importanza
({numref}`fig-jepa-tre-pezzi`).

```{figure} ../figures/jepa-tre-pezzi.svg
:name: fig-jepa-tre-pezzi
:alt: "Due rami. In alto il contesto passa per l'encoder e poi per il predictor, che esiste su un ramo solo ed è necessario. In basso il bersaglio passa per una copia dell'encoder aggiornata come media mobile dei pesi, che a certe condizioni si può togliere; la sua uscita va alla perdita con uno stop-gradient, anch'esso necessario, segnato da una croce sulla freccia. La perdita misura la distanza fra i due embedding."
:width: 100%

I tre pezzi dell'asimmetria. Il predictor, che sta su un ramo solo, e lo
stop-gradient sul ramo del bersaglio servono insieme; la copia lenta
dell'encoder, aggiornata come media mobile dei pesi, a certe condizioni si può
togliere senza che il sistema collassi.
```

`````{tab} Elementare

Un allievo guarda la parte visibile di una foto e prova a *descrivere* che
cosa c'è nella parte coperta. L'insegnante, che vede la foto intera, scrive
la descrizione giusta, e il voto misura quanto le due descrizioni coincidono.
Se allievo e insegnante potessero mettersi d'accordo, l'imbroglio sarebbe
immediato: risponderebbero entrambi, sempre, «boh». Le descrizioni sarebbero
identiche e i voti perfetti, senza che nessuno dei due avesse mai guardato la
foto.

La prima accortezza è che le lamentele sul voto non raggiungano mai
l'insegnante. In gergo si dice che l'insegnante non riceve il *gradiente*,
cioè la spinta a correggersi che dopo ogni voto torna indietro nella rete e
ne ritocca i numeri; interrompere questa spinta si chiama **stop-gradient**.
Così l'insegnante non può accordarsi con l'allievo per facilitare il
compito, e all'allievo non resta che inseguire le descrizioni
dell'insegnante.

La seconda accortezza riguarda l'allievo: la sua descrizione, prima di essere
confrontata con quella dell'insegnante, passa per un traduttore che lavora
soltanto per lui e che l'insegnante non ha, il *predictor*. Il traduttore rende
diversi i due ruoli, e nei sistemi reali è importante quanto il silenzio
dell'insegnante: se si toglie il traduttore, o si restituisce la voce
all'insegnante, l'imbroglio ricomincia.

La terza accortezza è usare come insegnante una **copia lenta
dell'allievo**. Non è una seconda rete addestrata a parte, ma l'allievo
com'era in media negli ultimi tempi: a ogni passo i numeri dell'insegnante si
spostano verso quelli dell'allievo, e il procedimento si chiama media mobile.
Lo spostamento è una piccola frazione della distanza, scelta dai ricercatori:
nel sistema reale, all'inizio, quattro parti su mille. Se un numero
dell'allievo passa da 10 a 20, quello dell'insegnante non salta a 20 ma
diventa 10,04, cioè recupera quattro millesimi dei dieci di differenza. Per
raggiungere l'allievo gli servono centinaia di passi, e intanto il bersaglio
cambia soltanto al ritmo con cui l'allievo migliora. Verso la fine
dell'addestramento la frazione scende a zero, e l'insegnante smette di
cambiare.

Delle tre accortezze, la lentezza è quella a cui a volte si rinuncia. Nella
mini-JEPA in PyTorch la si toglie e l'imbroglio non ricomincia. Un sistema
reale, SimSiam, ne fa a meno perdendo qualche punto; un altro, BYOL, senza di
essa crolla, a meno di far imparare il traduttore molto più in fretta. Chi ha
costruito le JEPA la mantiene e la dichiara essenziale. Che la lentezza aiuti
lo dicono i risultati; il perché preciso è ancora oggetto di studio.

`````

`````{tab} Superiore

Il rimedio adottato dai sistemi JEPA di Meta è l'asimmetria fra i due rami,
cioè la famiglia di rimedi che il {doc}`capitolo sull'auto-supervisione
</AutoSupervisione/famiglie>` chiama «rendere le due reti diverse». L'encoder
del target non viene addestrato con la retropropagazione, ma è mantenuto come
media mobile esponenziale (EMA, *exponential moving average*) dei pesi
dell'encoder di contesto:

$$
\bar{\phi} \;\leftarrow\; m\, \bar{\phi} + (1 - m)\, \phi,
$$

dove $\phi$ sono i pesi dell'encoder di contesto, $\bar{\phi}$ quelli
dell'encoder target e $m$ è un coefficiente di momento vicino a 1. In BYOL e in
parte della letteratura questo coefficiente si indica con $\tau$, un simbolo
che in questo capitolo indica già la temperatura del sogno; MoCo usa invece
$m$, come qui. In I-JEPA $m$ parte da 0,996, quindi a ogni passo il target si
sposta verso l'encoder corrente di una piccola frazione, dell'ordine dei
millesimi, della distanza che li separa. Il coefficiente cresce poi linearmente
fino a 1 nel corso dell'addestramento, e verso la fine il bersaglio smette del
tutto di muoversi. All'EMA si accompagna lo stop-gradient: la loss non si
propaga mai attraverso il ramo del target, che funge da puro riferimento. La
terza componente viene spesso dimenticata, perché le prime due riguardano il
ramo del target e questa sta sull'altro: è il predictor, presente soltanto sul
ramo del contesto, che rende l'asimmetria effettiva. Gli articoli di questa
famiglia nominano insieme tutte e tre le componenti.

Fra queste, l'EMA è quella a cui si può rinunciare, ma solo a certe
condizioni. Nella mini-JEPA in PyTorch, toglierla e mantenere il resto non
produce alcun collasso: la varietà delle rappresentazioni, cioè la
deviazione standard media delle loro componenti sul batch, anzi sale sopra
1,5.
SimSiam, già descritto nella {doc}`sezione sull'imparare a vedere senza
etichette </VisioneArtificiale/senza-etichette>`, ne fa a meno perdendo
qualche punto di accuratezza (71,3% contro il 74,3% di BYOL, a 800 epoche)
{cite}`chen2021exploring`. BYOL, invece, senza la media mobile collassa:
nell'ablazione a 300 epoche ottiene lo 0,3% di accuratezza, contro il 72,5%
del modello completo, e risale al 66,9% solo se il predictor riceve un tasso
di apprendimento dieci volte più alto {cite}`grill2020bootstrap`. Anche gli
autori di I-JEPA definiscono l'EMA «essenziale per addestrare» architetture
di questo tipo, e attribuiscono la difesa dal collasso all'asimmetria fra i
due rami nel suo insieme {cite}`assran2023self`.

Stop-gradient e predictor, invece, sono necessari insieme: in SimSiam basta
togliere l'uno o l'altro perché il sistema collassi
{cite}`chen2021exploring`. Nel 2020 BYOL aveva mostrato, per via empirica,
che un sistema senza coppie negative né termini contrastivi può non
collassare, e il risultato aveva sorpreso la comunità. Tian, Chen e Ganguli
{cite}`tian2021understanding` hanno poi analizzato la dinamica del predictor
che spiega il fenomeno; una comprensione teorica completa del *perché*,
tuttavia, manca ancora.

Il documento del 2022 {cite}`lecun2022path` discute anche l'alternativa con
regolarizzazione esplicita, sul modello di VICReg {cite}`bardes2022vicreg`,
in cui a proteggere dal collasso è la loss e non l'asimmetria. Oltre alla
distanza fra le due rappresentazioni, la loss contiene un termine a cerniera,
che mantiene sopra una soglia la deviazione standard di ogni componente nel
batch, e un termine che penalizza le covarianze fuori diagonale. La loss
completa, con i pesi dell'articolo originale, si trova nella {doc}`sezione
sulle famiglie dell'auto-supervisione </AutoSupervisione/famiglie>`, che la
confronta con Barlow Twins. Negli articoli che li presentano, I-JEPA e V-JEPA
si affidano invece all'asimmetria data dall'EMA.

`````

## I-JEPA: la scommessa alla prova delle immagini

Nel documento del 2022 la JEPA è soprattutto un diagramma. Il primo sistema
che ne porta il nome arriva l'anno successivo dal gruppo di LeCun a Meta AI: è
**I-JEPA** (*Image-based JEPA*, la JEPA per le immagini)
{cite}`assran2023self`, presentata alla conferenza CVPR. L'encoder è un
Vision Transformer, la rete che nella {doc}`sezione sui modelli multimodali
</Transformers/multimodalita>` divideva l'immagine in tessere e le trattava
come le parole di una frase {cite}`dosovitskiy2021image`. Il compito è un
indovinello: dato un solo blocco di *contesto* dell'immagine, il modello deve
prevedere che cosa c'è in quattro blocchi *bersaglio* nascosti. La novità
riguarda ciò che si prevede: [non i pixel dei blocchi mancanti, ma i loro
riassunti, calcolati dalla copia lenta dell'encoder]{.pt-matita}. Quella
copia è indicata con la sigla **EMA** (*exponential moving average*, media
mobile esponenziale), perché i suoi pesi sono una media mobile dei pesi
dell'encoder: a ogni passo si spostano di poco verso di essi.

`````{tab} Elementare

La scena è il gioco della cartolina strappata. Ti mostro una cartolina a cui
mancano quattro rettangoli e ti chiedo che cosa c'era in quei punti. Non ti
chiedo di *ridisegnare* i pezzi mancanti: questo sarebbe il compito
generativo, e ti costringerebbe a inventare dettagli che non puoi conoscere.
Ti chiedo di *descriverli*: «lì continua il muso del cane, girato verso
destra». A correggerti è la copia lenta di te stesso, che ha visto la
cartolina intera e ha scritto le sue descrizioni.

Due particolari fanno la differenza. Il primo è che i rettangoli nascosti
sono *grandi*. Per indovinare che cosa c'è in un pezzo grande devi aver
capito la scena («è un cane, quindi là sotto c'è una zampa»), mentre per
riempire un piccolo buco basta prolungare i bordi, senza capire niente. Il
secondo è che al modello non servono gli accorgimenti fatti a mano con cui di
solito si addestrano questi sistemi, cioè le versioni ritagliate, specchiate
o ricolorate della stessa foto: basta l'indovinello.

I risultati danno ragione alla scommessa. Con appena l’1% delle etichette di
ImageNet, cioè una dozzina di foto etichettate per categoria, I-JEPA
classifica meglio dei metodi che ricostruiscono i pixel: dà 73 risposte
giuste su cento, contro poco più di 71. Inoltre ci arriva con molto meno
calcolo. Il risparmio, però, non viene da passate sui dati più leggere: ogni
passata è anzi un poco più pesante, perché c'è una rete in più da far
funzionare. Il risparmio viene dal numero di passate, che è cinque volte più
piccolo.

`````

`````{tab} Superiore

L'encoder di contesto, un ViT, elabora soltanto le patch visibili del blocco
di contesto. Il predictor, un ViT più stretto, riceve $\mathbf{s}_x$ e, per
ciascuno degli $M = 4$ blocchi bersaglio, i token posizionali che indicano
*dove* prevedere. La loss è la media sugli $M$ blocchi delle distanze $L_2$
al quadrato fra le rappresentazioni predette e quelle prodotte dall'encoder
target:

$$
\mathcal{L} = \frac{1}{M} \sum_{i=1}^{M} \sum_{j \in B_i}
\big\lVert\, \hat{\mathbf{s}}_{y,j} - \mathbf{s}_{y,j} \,\big\rVert_2^2,
$$

dove $B_i$ è l'insieme delle patch del blocco bersaglio $i$, e
$\hat{\mathbf{s}}_{y,j}$ e $\mathbf{s}_{y,j}$ sono la rappresentazione
predetta e la rappresentazione bersaglio della singola patch $j$. Il
confronto avviene quindi patch per patch, e non fra due riassunti dell'intero
blocco. V-JEPA e V-JEPA 2 sostituiscono poi la norma $L_2$ al quadrato con la
norma $L_1$, che gli autori trovano più stabile {cite}`bardes2024revisiting`;
anche l'energia con cui V-JEPA 2-AC pianifica è calcolata in norma $L_1$.

Un dettaglio dell'architettura è decisivo: l'encoder target elabora
l'immagine intera, e i bersagli si ottengono mascherando la sua *uscita*, non
il suo ingresso. In questo modo ogni rappresentazione bersaglio incorpora il
contesto globale dell'immagine ed è semanticamente ricca. Non servono
augmentation costruite a mano: né ritagli multipli (*multi-crop*), né
alterazioni casuali del colore (*color jitter*).

Su ImageNet-1K con l’1% delle etichette, un ViT-H/14 pre-addestrato con
I-JEPA raggiunge il 73,3% di accuratezza top-1 (il 77,3% con un ViT-H/16 a
risoluzione 448) {cite}`assran2023self`. MAE, il metodo generativo che
ricostruisce i pixel mascherati, si ferma al 71,5%; iBOT arriva al 69,7%, ma
con un ViT-B/16, cioè con un modello molto più piccolo. Nella stessa tabella
data2vec {cite}`baevski2022data2vec`, che anch'esso predice, invece dei
pixel, le rappresentazioni di una rete insegnante aggiornata per EMA, arriva
al 73,3% con un ViT-L/16, e MSN, che usa le augmentation, al 75,7%. I-JEPA ha
dunque un vantaggio netto sui metodi che ricostruiscono i pixel, non
sull'intera famiglia dei metodi che predicono nello spazio latente, di cui
data2vec è un predecessore. Infine, il pre-addestramento del ViT-H/14
richiede meno di 1200 ore-GPU (meno di 72 ore su 16 A100), cioè oltre dieci
volte meno di MAE a parità di architettura.

Il risparmio, però, non deriva da un passo più economico. Calcolare i
bersagli nello spazio delle rappresentazioni, invece che in quello dei pixel,
aumenta il costo di ciascun passo, perché occorre eseguire anche il secondo
encoder: secondo l'articolo, ogni iterazione costa circa il 7% in più. Si
riduce invece il *numero* di iterazioni, di circa cinque volte (300 epoche di
pre-addestramento contro le 1600 di MAE). Cinque volte meno passi, ciascuno
più costoso del 7%, non bastano però a spiegare un fattore dieci. L'articolo
non concilia i tre numeri, e il fattore dieci va letto come lo dichiara: un
confronto fra due addestramenti completi, non fra due costi per iterazione.

`````

## Dal fotogramma al film: V-JEPA

Le immagini erano la prima prova; il progetto di LeCun, però, riguarda il
*futuro*, e il futuro si osserva nei video. **V-JEPA**
{cite}`bardes2024revisiting` (2024) estende lo schema dalla dimensione
spaziale a quella spazio-temporale, cioè aggiunge il tempo all'altezza e alla
larghezza dell'immagine. Si copre una regione del video, un'operazione che si
chiama **mascherare**, e se ne prevedono le rappresentazioni a partire dal
resto.

Un dettaglio mostra quanto i video pongano un problema diverso. Un video è una
pila di fotogrammi, e fotogrammi vicini si somigliano quasi in tutto. Se la
maschera coprisse zone diverse in fotogrammi diversi, il modello potrebbe
barare, copiando dal fotogramma accanto la parte che manca in quello da
completare. Per questo la maschera ha la forma di un **tubo**: all'interno di
una stessa clip la regione coperta resta ferma e attraversa la pila da parte a
parte, come un foro che buca tutte le carte di un mazzo nello stesso punto
({numref}`fig-maschera-a-tubo`). La posizione del foro si estrae a caso per
ogni clip. La maschera è anche estesa: in media copre circa il 90% del video, e
dalla piccola parte che resta visibile non si può ricostruire ciò che manca
prolungandone i bordi. Per indovinare il resto bisogna aver capito la scena.

Queste due proprietà, la forma a tubo e l'estensione, non bastano però da
sole, perché conta anche come è distribuita la regione coperta. [Coprire il
90% del video con molti tubi sottili e sparsi lascia ovunque un bordo da cui
completare]{.pt-matita}, e gli autori hanno provato anche questa variante:
nel riconoscimento delle azioni nei video, il modello che ne risulta dà 51,5
risposte giuste su cento invece di 72,9 {cite}`bardes2024revisiting`.
Funzionano invece blocchi grandi e contigui, ripetuti identici su tutta la
clip, di due tipi: otto blocchi, ciascuno grande il 15% del fotogramma,
oppure due blocchi, ciascuno grande il 70%. Secondo gli autori la loro unione
copre in media il 90%. Per la stessa ragione, nelle immagini, i rettangoli
nascosti sono grandi.

```{figure} ../figures/maschera-a-tubo.svg
:name: fig-maschera-a-tubo
:alt: "Confronto fra due modi di coprire un video, disegnato come una fila di quattro fotogrammi che scorrono nel tempo. In alto, la maschera che si sposta: il rettangolo coperto cade in un punto diverso in ciascun fotogramma, e una freccia mostra che la regione coperta nel terzo fotogramma è scoperta nel secondo, quindi la si può copiare da lì. In basso, la maschera a tubo: il rettangolo coperto sta nello stesso punto in tutti e quattro i fotogrammi, e la fascia che li attraversa disegna un tubo; nessun fotogramma mostra quello che gli altri nascondono, e non c'è niente da copiare."
:width: 92%

Perché la maschera non si sposta. Sopra, una regione che cambia posto a ogni
fotogramma: la parte nascosta in uno sta scoperta in quello accanto, e
prevederla è copiare. Sotto, la stessa regione tenuta ferma, che attraversa la
clip da parte a parte: nessun fotogramma mostra la parte che gli altri nascondono.
```

Addestrato in questo modo su due milioni di video pubblici, senza etichette,
senza testo e senza ricostruzione, V-JEPA produce rappresentazioni di cui
bisogna poi misurare la qualità; e il modo in cui le si misura conta quanto
il risultato.

`````{tab} Elementare

Come si verifica che cosa ha imparato un modello a cui nessuno ha insegnato
niente? Prima si **congela** la rete, cioè la si blocca così com'è e non la
si addestra più, perché altrimenti non si saprebbe che cosa sapeva *prima*
dell'esame. Poi sopra la rete si mette un esaminatore, addestrato a parte,
che riceve soltanto i riassunti prodotti dalla rete e deve rispondere a una
domanda utile: «che cosa sta facendo la persona in questo video?». Se
l'esaminatore ci riesce, vuol dire che l'informazione nei riassunti c'era.

Le raccolte di video su cui si svolge l'esame sono le stesse per tutti, così
che si possano confrontare i risultati di gruppi diversi: si chiamano
**banchi di prova** (*benchmark*), e in questo caso sono due. Il primo chiede
di riconoscere che cosa succede nella scena: chi nuota, chi suona, chi taglia
le verdure. Il secondo, il più importante, misura la comprensione del
*movimento* e non dell'aspetto. Non basta riconoscere gli oggetti: bisogna
distinguere «spingere qualcosa da sinistra a destra» da «spingere qualcosa da
destra a sinistra», che sono la stessa scena al contrario. V-JEPA ottiene
buoni risultati su tutti e due, con otto risposte giuste su dieci sulla
scena e sette su dieci sul movimento.

C'è però un'avvertenza, che vale per tutti gli esami condotti in questo modo:
più l'esaminatore è bravo, meno si capisce a chi spetti il merito. Se
l'esaminatore è un programma molto semplice, ciò che risponde lo ha trovato
già pronto nei riassunti; se è una rete capace, una parte del lavoro può
averla svolta lui. Nel caso di V-JEPA l'esaminatore è del secondo tipo: una
piccola rete addestrata apposta, che nella versione successiva del sistema
diventa ancora più grande. Quel «sette su dieci» dice quindi quanto sia
facile estrarre dai riassunti l'informazione sul movimento, e questo non
equivale a dire che il modello «ha capito». Il confronto fra sistemi diversi
resta valido, purché l'esaminatore sia identico per tutti: per questo il
punteggio si dà insieme al nome di chi ha corretto l'esame.

`````

`````{tab} Superiore

Con la rete congelata e una sonda (*probe*) addestrata a parte, V-JEPA
raggiunge l’81,9% su Kinetics-400, un banco di prova di riconoscimento delle
azioni (chi nuota, chi suona), e il 72,2% su Something-Something-v2, che
richiede di capire il *movimento* («spingere qualcosa da sinistra a destra»)
e non solo l'aspetto.

La sonda del protocollo è un *attentive probe*, molto più complesso di una
testa lineare. È composta da uno strato di cross-attention con un token di
query appreso, la cui uscita si somma al token di query attraverso una
connessione residua e passa in un MLP a due strati, poi in una LayerNorm e
infine in un classificatore lineare. Rispetto alla semplice media delle
feature, la sonda attentiva guadagna 17 punti su Kinetics-400 e 16,1 su
Something-Something-v2 {cite}`bardes2024revisiting`. Uno strato di
cross-attention, infatti, non è un classificatore lineare, ma un aggregatore
*addestrato* che decide quali token considerare. Fra i due estremi, la
«regressione logistica sopra feature congelate» e il «fine-tuning completo»,
una sonda di questo tipo è molto più vicina al secondo di quanto la parola
«testa» lasci intendere. In V-JEPA 2 la sonda cresce ancora: diventa una pila
di quattro blocchi transformer, l'ultimo dei quali sostituisce la
self-attention con una cross-attention a query appresa: sopra il backbone
congelato c'è ormai un modello a sé, più che una testa.

Ne segue una cautela nella lettura dei risultati, la stessa che la
{doc}`sezione sui simulatori e il dibattito
</WorldModels/simulatori-e-dibattito>` applica al sondaggio di Othello-GPT. Il
protocollo misura quanto le rappresentazioni congelate rendano estraibile
l'informazione sul movimento, non quanto il modello la «capisca», e non
distingue fra due ipotesi: che l'informazione fosse già presente nel
backbone, oppure che l'avesse costruita la sonda. Più la sonda è capace, meno
il merito è attribuibile al solo backbone. Il confronto fra metodi resta
valido finché la sonda è la stessa per tutti, e per questo il protocollo va
dichiarato insieme al numero.

`````

## V-JEPA 2: il world model tocca il mondo

Nel giugno 2025 arriva il passo successivo: usare il modello per *agire*.
**V-JEPA 2** {cite}`assran2025vjepa` applica lo stesso schema su scala più
grande, con un modello da circa un miliardo di parametri addestrato su più di
un milione di ore di video presi da internet, e i punteggi salgono di
conseguenza. Sul banco di prova del movimento, quello dello «spingere da
sinistra a destra», le risposte giuste passano da sette a quasi otto su dieci
(77,3% su Something-Something-v2).

Segue un esame più difficile, l'anticipazione: guardando una cucina ripresa in
soggettiva, il modello deve indovinare che cosa farà la persona nel secondo
successivo. Può proporre cinque risposte, e si conta quante volte quella giusta
è fra le cinque; del punteggio si fa poi la media sui tipi di azione, così che
le azioni rare pesino quanto quelle frequenti. Questa misura si chiama
*recall@5*. V-JEPA 2 arriva a 39,7 su cento, mentre il miglior sistema
precedente, otto volte più grande, si fermava a 27,6. È un progresso notevole
in un compito che resta in gran parte irrisolto, e già questo è un buon motivo
per diffidare di chi riassume risultati simili dicendo che il modello «ci
riesce».

La parte concettualmente nuova è **V-JEPA 2-AC** (*action-conditioned*,
condizionato alle azioni), la variante che arriva a controllare un robot
reale. Il meccanismo è quello della JEPA generale, applicato a un braccio
meccanico. Al robot si fornisce un’**immagine-obiettivo** (la tazza sopra il
piatto), e [il modello immagina l'effetto di centinaia di comandi possibili e
sceglie quello il cui esito previsto è più vicino all'obiettivo]{.pt-matita}.
Poi esegue il comando, osserva il risultato e ricomincia da capo, un comando
alla volta. La distanza dal progetto del 2022 è netta: là l'agente
immaginava intere sequenze di azioni prima di muoversi, mentre il robot reale
per ora ne immagina una sola alla volta, e già così impiega sedici secondi.
Immaginare prima di muoversi è il principio del controllo predittivo basato
su modello (*model predictive control*).

`````{tab} Elementare

A questo robot nessuno mostra come si fa. Gli si fanno guardare
registrazioni di bracci robotici al lavoro, una sessantina d'ore prese da un
dataset pubblico, cioè da una raccolta di dati preparata per addestrare
modelli, che chiunque può scaricare. Le registrazioni riportano anche
come si è mosso il braccio istante per istante, perché la macchina registra
questa informazione mentre lavora. Nessuno ha annotato invece tutto il resto:
quale compito si stesse svolgendo, se fosse riuscito, se chi guidava il braccio
fosse bravo. Quei video sono descritti come «non etichettati» proprio per
questo: manca il giudizio su che cosa si stesse facendo e su come sia andata,
non l'informazione sui movimenti. La
parte del sistema che guarda i video resta com'era, con ciò che aveva
imparato da internet; si addestra soltanto la parte che immagina l'effetto di
un comando.

Poi lo si porta in due laboratori che non aveva mai visto, senza un solo
minuto di pratica in quegli ambienti. Questa condizione si chiama
*zero-shot*, «a colpo zero»: nemmeno un tentativo di prova.

Per giudicare i risultati, però, servono le cifre e non gli aggettivi,
perché «riesce» dice troppo. Raggiungere un punto gli riesce sempre. Posare
un oggetto nel posto giusto gli riesce circa tre volte su quattro, afferrare
una tazza due volte su tre, afferrare una scatola una volta su quattro. Per
posare un oggetto, inoltre, una sola foto dell'obiettivo non gli basta:
gliene servono tre, e a sceglierle è una persona.

Per ogni singolo movimento il robot impiega sedici secondi a immaginare,
perché prima di scegliere il comando da eseguire ne valuta moltissimi. Ne
sorteggia ottocento, tiene i dieci il cui esito finisce più vicino
all'obiettivo, e sorteggia gli ottocento del giro successivo tutti attorno a
quei dieci. Sono dieci giri, cioè ottomila futuri immaginati per muovere un
dito. È un inizio notevole, ma il robot non è ancora un maggiordomo.

`````

`````{tab} Superiore

Sopra l'encoder congelato si addestra un predictor condizionato alle azioni,
usando meno di 62 ore di video del dataset pubblico DROID. L'espressione «non
etichettati» che l'articolo usa per questi video si fraintende facilmente,
perché le azioni sono presenti e su di esse poggia tutta la variante AC. Il
predictor riceve, interlacciati nel tempo, le mappe di feature, lo stato
dell'end-effector (posizione, tre angoli di Eulero, apertura della pinza) e
le azioni, dove l'azione è definita come la variazione dello stato
dell'end-effector fra fotogrammi adiacenti. *Unlabeled*, nell'articolo, vuol
dire un'altra cosa, dichiarata esplicitamente: mancano i metadati sulla
ricompensa, su quale compito fosse in corso e sull'esito del tentativo. La
distinzione tornerà utile davanti a Genie, che non dispone delle azioni e
deve inferirle.

La pianificazione è un controllo predittivo a orizzonte recedente. Siano
$\mathbf{s}_k$ la rappresentazione del fotogramma corrente, $\mathbf{e}_k$
lo stato dell'end-effector e $\mathbf{s}_g$ la rappresentazione
dell'immagine-obiettivo; si cerca

$$
\mathbf{a}^\star_{1:T} = \arg\min_{\hat{\mathbf{a}}_{1:T}}
\big\lVert\, g_\theta(\hat{\mathbf{a}}_{1:T};\, \mathbf{s}_k, \mathbf{e}_k) - \mathbf{s}_g \,\big\rVert_1,
$$

dove $g_\theta$ è il predictor condizionato alle azioni, srotolato per $T$
passi. Si tratta di un'energia della coppia (azioni, obiettivo), minimizzata
sulle azioni come la JEPA generale minimizzava la propria sulla variabile
latente {cite}`assran2025vjepa`. Della sequenza ottima si esegue soltanto la
prima azione, poi si osserva il nuovo stato e si ripianifica. Il compito non è
espresso come una ricompensa, ma come un'immagine da raggiungere, e quindi sta
dentro l'energia. L’{doc}`inferenza attiva </WorldModels/inferenza-attiva>` va
oltre, e mette le preferenze nei priori del modello.

L'ottimizzazione usa il *Cross-Entropy Method*: si campionano 800 soluzioni
candidate da distribuzioni gaussiane, si tengono le dieci migliori, se ne
ricalcolano media e varianza e si ripete per dieci iterazioni. Nei compiti
riportati l'orizzonte è $T = 1$, cioè si ottimizza una sola azione per volta.
Gli autori lo ritengono sufficiente perché i compiti considerati si possono
risolvere in modo pressoché greedy, scegliendo a ogni passo l'azione migliore
nell'immediato, e osservano che anche orizzonti più lunghi funzionano, ma
richiedono più calcolo. Il costo è di 16 secondi di calcolo per ogni singola
azione, su una sola scheda grafica da gioco.

I tassi di successo, mediati sui due laboratori, mostrano a che punto è la
ricerca: *reach* 100%, pick-and-place della tazza 80% e della scatola 65%,
presa della tazza 65%, presa della scatola 25%. Afferrare una scatola riesce
una volta su quattro, e con numeri così piccoli il margine di incertezza è
ampio. Ogni percentuale è la media di dieci prove per laboratorio, cioè di
venti prove in tutto, e cinque successi su venti non bastano a distinguere
un sistema che riesce una volta su dieci da uno che riesce quasi una volta su
due.

Il confronto con altri sistemi, valutati con lo stesso protocollo, dà la
misura del risultato. Octo, addestrato per imitazione sullo stesso DROID,
afferra la tazza nel 15% dei casi e la scatola mai, e completa il
pick-and-place nel 15% e nel 10% dei casi. Cosmos, un generatore di video
usato come world model, impiega quattro minuti per ogni azione, e nel secondo
laboratorio non completa nessun pick-and-place.

Il pick-and-place, che dopo il *reach* ottiene il tasso più alto, non si
guida con un'immagine sola. Gli autori ne forniscono tre (oggetto afferrato,
oggetto vicino alla meta, oggetto posato) e passano dall'una all'altra dopo
un numero fisso di passi. A scomporre l'obiettivo è dunque una persona, e
questa è una conseguenza dell'orizzonte $T = 1$: fra i limiti del sistema gli
autori indicano proprio il pick-and-place *senza* sotto-obiettivi. Oltre al
controllo, il sistema, allineato con un modello di linguaggio, affronta anche
compiti di *video question answering*. Con questo lavoro la via di LeCun esce
dal diagramma e arriva al mondo fisico, anche se in compiti ancora semplici.

`````

## Tre famiglie per imparare senza etichette

I principali metodi per imparare senza annotazioni umane si possono
raggruppare in tre famiglie, se li si classifica secondo *dove* avviene la
previsione. Il {doc}`capitolo sull'auto-supervisione
</AutoSupervisione/famiglie>` li classifica invece secondo ciò che impedisce
al modello di rispondere sempre allo stesso modo, e ne conta quattro. Sono
due classificazioni degli stessi metodi secondo criteri diversi, e ogni
metodo trova posto in entrambe.

`````{tab} Elementare

Tre studenti hanno gli stessi libri e nessun professore. Il primo studia
**ricopiando con i buchi**: cancella pezzi del testo e si esercita a
riscriverli identici, parola per parola o pixel per pixel. È il metodo
*generativo*, quello di BERT con le frasi (gli «esercizi a buchi» del
capitolo sui Transformer) e di **MAE** con le foto (*Masked Autoencoder*,
«autoencoder mascherato»): a MAE si copre un pezzo di immagine, e il modello
deve ridisegnarlo.

Il secondo studia con il **gioco delle coppie**: mescola foto e didascalie e
impara a dire quali vanno insieme e quali no. È il metodo *contrastivo*,
quello di CLIP (*Contrastive Language–Image Pre-training*, addestramento per
contrasto di lingua e immagini), che avvicina ogni immagine alla sua
descrizione e la allontana dalle altre.

Il terzo, che segue la via JEPA, studia **prevedendo il riassunto**: copre un
pezzo e, invece di ricopiarlo, ne prevede la *descrizione*, che confronta con
quella prodotta da una copia lenta di sé stesso.

I tre metodi non formano una classifica. Ricopiare con i buchi si è affermato
nel linguaggio, il gioco delle coppie ha unito immagini e parole, e prevedere
il riassunto è una scommessa sul futuro e sul video. Sono tre risposte
diverse alla stessa domanda: di ciò che manca, che cosa serve prevedere?

`````

`````{tab} Superiore

**Generativa.** Si ricostruisce l'input nello spazio dell'input. Il masked
language modeling di BERT {cite}`devlin2019bert` predice i token mascherati
con una cross-entropia sul vocabolario; MAE fa lo stesso con i pixel delle
patch mascherate, con una loss $L_2$. Il metodo funziona molto bene sul
testo, dove i token sono discreti e la softmax rappresenta senza difficoltà
l'incertezza. È invece meno efficace su segnali continui ad alta dimensione,
dove un equivalente della softmax non esiste e ricostruire costringe a
modellare anche l'irrilevante: è l'argomento centrale di
{cite}`lecun2022path`.

**Contrastiva.** Si impara una geometria, avvicinando le coppie compatibili e
allontanando quelle incompatibili (CLIP {cite}`radford2021learning`, con la
loss InfoNCE su coppie immagine–didascalia). Nel linguaggio dei modelli a
energia, l'energia viene abbassata sulle coppie giuste e *alzata
esplicitamente* sui controesempi, con la nota difficoltà di trovarne
abbastanza in alta dimensione.

**Predittiva nello spazio latente.** È la famiglia JEPA, in cui l'energia è
l'errore di predizione tra embedding. Non c'è ricostruzione né coppia negativa,
e il collasso si evita per asimmetria architetturale (lo stop-gradient, con
l'EMA a stabilizzare) o per regolarizzazione esplicita (varianza/covarianza).
La famiglia contrastiva ottiene lo stesso effetto per un'altra via, alzando
l'energia sui controesempi. È la più giovane delle tre famiglie, e quella su
cui pesa la scommessa più grande.

`````

## Una scommessa aperta

[La via di LeCun è una linea di ricerca in corso, non un traguardo
raggiunto]{.pt-matita}. Sui banchi di prova considerati le rappresentazioni
JEPA sono competitive con quelle dei metodi concorrenti, senza superarle
sempre, e nel confronto fra I-JEPA e MAE richiedono molto meno calcolo di
pre-addestramento. V-JEPA 2-AC ha mostrato che un world model
auto-supervisionato può guidare un braccio robotico in compiti semplici, con
tassi di successo fra il 25% e il 100% a seconda del compito.

Dell'architettura a sei moduli del 2022, però, la maggior parte resta sulla
carta. Mancano il configuratore, il ragionamento a lungo orizzonte, cioè su
lunghe catene di conseguenze, e la JEPA gerarchica, organizzata a livelli: il
livello più alto pianifica a grandi passi («esco di casa, vado alla
stazione») e quelli inferiori ne completano i dettagli, ciascuno sulla
propria scala di tempo.

I critici, da parte loro, fanno notare che la storia recente è stata severa
con le previsioni secondo cui i modelli generativi sarebbero rimasti
insufficienti: cresciuti in dimensioni e in dati, questi modelli continuano a
mostrare capacità che quelle previsioni escludevano. L'argomento più forte
dei critici è un esperimento, raccontato nella {doc}`sezione sui simulatori e
il dibattito </WorldModels/simulatori-e-dibattito>`: un modello addestrato
soltanto a indovinare la mossa successiva di un gioco da tavolo costruisce al
suo interno una rappresentazione della scacchiera, e la usa
{cite}`li2023emergent`. Va presa con cautela, invece, l'idea che la coerenza
fisica dei generatori di video migliori spontaneamente man mano che li si
ingrandisce: per i sistemi più avanzati le fonti sono annunci aziendali
accompagnati da dimostrazioni selezionate, e l'affermazione va verificata,
non data per buona.

Se per capire il mondo occorra smettere di generarlo, o se generare *sia* un
modo di capire, è la domanda che divide il campo, e LeCun ha legato a questa
domanda la propria carriera. La stessa sezione sui simulatori affronta il
fronte opposto del dibattito, i simulatori generativi di video da Sora a
Genie, e si chiede se un modello che *disegna* futuri plausibili abbia
capito la fisica o abbia soltanto imparato a imitarla.

## Una mini-JEPA in PyTorch

Tutte le componenti della JEPA (encoder, copia lenta EMA, predictor, loss fra
embedding) si possono scrivere in una pagina di PyTorch. L'esperimento è in
miniatura: ogni «immagine» è una scena artificiale composta da 8 patch, cioè
da 8 tessere come quelle in cui un Vision Transformer divide un'immagine; qui
le tessere sono generate a partire da un contenuto comune, a cui si aggiunge
rumore. Il modello vede 6 tessere di contesto e deve prevedere l’embedding
delle 2 tessere coperte, non i loro valori. Il bersaglio lo calcola la copia
lenta, che non riceve gradiente: è lo stop-gradient tradotto in codice, una
delle tre componenti con cui i sistemi JEPA si difendono dal collasso.

```python
import copy
import torch
from torch import nn

torch.manual_seed(0)

DIM_PATCH, DIM_EMB = 16, 32
N_PATCH, N_CONTESTO = 8, 6          # per scena: 6 patch visibili, 2 mascherate

# Mappa fissa dal "contenuto" della scena all'aspetto delle patch
PROIEZIONE = torch.randn(4, DIM_PATCH)

def genera_batch(n=256):
    """Ogni scena nasce da un contenuto nascosto comune alle sue 8 patch."""
    contenuto = torch.randn(n, 1, 4)               # il "succo" della scena
    patch = contenuto @ PROIEZIONE                 # come il succo appare
    return patch + 0.25 * torch.randn(n, N_PATCH, DIM_PATCH)  # dettagli casuali

# Encoder (l'allievo), predictor, ed encoder target (la copia lenta)
encoder = nn.Sequential(
    nn.Linear(DIM_PATCH, 64), nn.ReLU(), nn.Linear(64, DIM_EMB))
predictor = nn.Sequential(
    nn.Linear(DIM_EMB, 64), nn.ReLU(), nn.Linear(64, DIM_EMB))

encoder_target = copy.deepcopy(encoder)
for p in encoder_target.parameters():
    p.requires_grad_(False)          # stop-gradient: il bersaglio non si allena

@torch.no_grad()
def aggiorna_target(m=0.996):
    """EMA: il target insegue lentamente l'encoder, e non ne riceve mai
    il gradiente. Quel 'mai' è la difesa dal collasso: senza gradiente il
    target non può accordarsi con l'encoder per appiattire tutti gli
    embedding sulla stessa costante. L'EMA aggiunge la lentezza."""
    for p, p_t in zip(encoder.parameters(), encoder_target.parameters()):
        p_t.mul_(m).add_((1.0 - m) * p)

opt = torch.optim.Adam(
    list(encoder.parameters()) + list(predictor.parameters()), lr=1e-3)

for passo in range(1, 601):
    patch = genera_batch()                          # (256, 8, 16)
    # contesto -> embedding riassuntivo (media delle 6 patch visibili)
    s_x = encoder(patch[:, :N_CONTESTO]).mean(dim=1)        # (256, 32)
    # target -> embedding calcolato dalla copia lenta, senza gradiente
    with torch.no_grad():
        s_y = encoder_target(patch[:, N_CONTESTO:]).mean(dim=1)  # (256, 32)
    s_y_pred = predictor(s_x)                       # predizione tra embedding
    loss = nn.functional.mse_loss(s_y_pred, s_y)    # voto fra riassunti

    opt.zero_grad()
    loss.backward()
    opt.step()
    aggiorna_target()                               # un passetto di EMA

    if passo in (1, 100, 200, 400, 600):
        # se gli embedding collassassero, questa varietà scenderebbe verso 0
        varieta = s_y.std(dim=0).mean().item()
        print(f"passo {passo}: loss {loss.item():.2g}  "
              f"varietà degli embedding {varieta:.2f}")
```

```text
passo 1: loss 0.23  varietà degli embedding 0.38
passo 100: loss 0.0094  varietà degli embedding 0.46
passo 200: loss 0.0054  varietà degli embedding 0.57
passo 400: loss 0.0052  varietà degli embedding 0.77
passo 600: loss 0.0068  varietà degli embedding 1.00
```

In un centinaio di passi la loss crolla da 0,23 a meno di 0,01. Nel frattempo
la «varietà» degli embedding, cioè la misura di quanto i riassunti di scene
diverse restano diversi fra loro, non scende verso zero, come farebbe se le
rappresentazioni si stessero appiattendo, ma passa da 0,38 a 1,00. La varietà
è la deviazione standard di ogni componente sul batch, mediata sulle 32
componenti. Il modello impara a prevedere il *contenuto* delle tessere
coperte, che è condiviso con il contesto, e ignora il rumore, che non è
prevedibile.

Questi numeri non dicono quale componente sostenga il risultato. Per
scoprirlo si tolgono le componenti una alla volta, e si ripete ogni prova con
tre semi diversi.

```python
import statistics

def prova(togli=(), seme=0, passi=600):
    """La mini-JEPA rifatta da capo, senza i pezzi nominati in `togli`."""
    torch.manual_seed(seme)
    proiezione = torch.randn(4, DIM_PATCH)
    enc = nn.Sequential(
        nn.Linear(DIM_PATCH, 64), nn.ReLU(), nn.Linear(64, DIM_EMB))
    pred = nn.Sequential(
        nn.Linear(DIM_EMB, 64), nn.ReLU(), nn.Linear(64, DIM_EMB))
    enc_lento = copy.deepcopy(enc).requires_grad_(False)
    opt = torch.optim.Adam([*enc.parameters(), *pred.parameters()], lr=1e-3)
    for _ in range(passi):
        patch = (torch.randn(256, 1, 4) @ proiezione
                 + 0.25 * torch.randn(256, N_PATCH, DIM_PATCH))
        s_x = enc(patch[:, :N_CONTESTO]).mean(dim=1)
        maestro = enc if "EMA" in togli else enc_lento  # senza EMA: l'allievo
        with torch.set_grad_enabled("stop-gradient" in togli):
            s_y = maestro(patch[:, N_CONTESTO:]).mean(dim=1)
        s_y_pred = s_x if "predictor" in togli else pred(s_x)
        loss = nn.functional.mse_loss(s_y_pred, s_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():                           # il passetto di EMA
            for p, p_l in zip(enc.parameters(), enc_lento.parameters()):
                p_l.mul_(0.996).add_(0.004 * p)
    return loss.item(), s_y.std(dim=0).mean().item()

for togli in [(), ("EMA",), ("EMA", "stop-gradient"), ("predictor",)]:
    esiti = [prova(togli, seme) for seme in range(3)]
    nome = " e ".join(togli) or "niente"
    varieta = "  ".join(f"{v:.2f}" for _, v in esiti)
    loss = statistics.mean(l for l, _ in esiti)
    print(f"tolto {nome:<21} loss {loss:<7.1g} varietà: {varieta}")
```

```text
tolto niente                loss 0.006   varietà: 1.00  0.82  0.88
tolto EMA                   loss 0.02    varietà: 1.64  1.51  1.65
tolto EMA e stop-gradient   loss 0.0005  varietà: 0.05  0.05  0.05
tolto predictor             loss 0.001   varietà: 0.39  0.36  0.37
```

Togliere la copia lenta, cioè calcolare il bersaglio con l'encoder stesso ma
sempre senza gradiente, non provoca alcun collasso: la varietà, anzi, sale
sopra 1,5, anche se in un esperimento così semplice questo non implica
rappresentazioni migliori. Togliere insieme la copia lenta e lo stop-gradient
riporta invece i due rami nella stessa rete, libera di accordarsi con sé
stessa. La loss scende a cinque decimillesimi e la varietà crolla a 0,05,
cioè scene diverse finiscono per avere quasi lo stesso riassunto: è il
collasso, l'energia zero ovunque.

Togliere il predictor, in questo esperimento, non provoca il collasso: la
varietà resta al valore iniziale, attorno a 0,4, e non cresce. L'esperimento
in miniatura mostra quindi il ruolo dello stop-gradient, ma non quello del
predictor. Il ruolo del predictor è documentato da SimSiam su dati reali,
dove togliere il predictor o lo stop-gradient provoca il collasso
{cite}`chen2021exploring`.

Resta una cautela sulla misura stessa. La varietà è una deviazione standard
media, e rileva il collasso completo; non rileva invece quello parziale, in
cui gli embedding restano diversi fra loro ma si schiacciano su poche
direzioni dello spazio. Questo collasso più sottile, e le misure capaci di
rilevarlo, sono l'argomento della {doc}`sezione sul collasso e la sua misura
</AutoSupervisione/collasso-e-misura>`.

Rispetto ai sistemi reali, all'esperimento mancano i Vision Transformer al
posto delle due piccole reti (uno per l'encoder, uno più stretto per il
predictor), l'indicazione di *dove* si trova ogni tessera da prevedere e la
scala dei dati, milioni di immagini e di ore di video. La logica, però, è la
stessa.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Nel 2022 LeCun pubblica un documento di 62 pagine {cite}`lecun2022path`
  che non contiene risultati: è un progetto, il disegno di come dovrebbe
  essere fatta, secondo lui, una macchina che capisce il mondo. La macchina è
  fatta di sei parti, e al centro c'è un modello del mondo che impara
  guardando, senza che nessuno gli spieghi niente.
- Prevedere l'immagine esatta è la strada sbagliata, come mostra la storia
  del bicchiere in bilico. Il futuro può andare in mille modi e nessuna
  decisione dipende dalla forma della terza scheggia, quindi un modello
  obbligato a disegnare *una* sola foto finisce per disegnare la media
  sfocata di tutte. LeCun propone di prevedere il succo della scena, non la
  foto.
- Prevedere il succo ha un pericolo: allievo e insegnante possono accordarsi
  per rispondere sempre «boh», e questo si chiama collasso. Lo impediscono
  due accortezze insieme. L'insegnante non riceve mai lamentele sul voto,
  quindi non può accordarsi con l'allievo per facilitare il compito, e
  l'allievo passa la sua descrizione per un traduttore che l'insegnante non
  ha. Aiuta anche che l'insegnante sia una copia lenta dell'allievo: chi ha
  costruito le JEPA mantiene la copia lenta, ma in un altro sistema la si è
  tolta senza che crollasse, e in un terzo no.
- La prova sulle immagini è il gioco della cartolina strappata: si coprono
  quattro rettangoli grandi e si chiede di *descriverli*, non di
  ridisegnarli. Il metodo funziona e impara con molto meno calcolo dei
  metodi che ridisegnano, non perché ogni passo costi meno, ma perché ne
  servono molti meno.
- Nei video la parte coperta diventa un tubo, fermo nello stesso punto per
  tutta la clip, così che il modello non possa copiare dal fotogramma
  accanto. L'ultima versione arriva a guidare un braccio robotico in due
  laboratori mai visti, con un'immagine dell'obiettivo al posto delle
  istruzioni: prima immagina, poi si muove. I risultati vanno però letti con
  misura: afferrare una tazza gli riesce due volte su tre, una scatola una
  volta su quattro, e ogni movimento richiede sedici secondi di calcolo.
- Ci sono tre modi di studiare senza professore, uno per ciascuno dei tre
  studenti: ricopiare con i buchi, il gioco delle coppie, prevedere il
  riassunto. Prevedere il riassunto è la via JEPA, la più giovane delle tre.
  Le ragioni di chi scommette invece sul generare si trovano nella
  {doc}`sezione sui simulatori </WorldModels/simulatori-e-dibattito>`.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Nel 2022 LeCun pubblica su OpenReview *A Path Towards Autonomous Machine
  Intelligence* {cite}`lecun2022path`, un progetto di architettura e non un
  articolo di risultati: sei moduli (percezione, world model, costo, attore,
  memoria a breve termine, configuratore) organizzati attorno a un world
  model appreso per auto-supervisione.
- Predire nello spazio dei pixel è la strada sbagliata, perché il futuro è
  molteplice e pieno di dettagli irrilevanti, e minimizzare l'errore
  quadratico produce la media sfocata dei futuri. La JEPA predice nello
  spazio delle rappresentazioni: è un'architettura a energia non
  normalizzata, in cui l'energia è l'errore di predizione tra embedding.
  L'architettura permette all'encoder del target di scartare l'irrilevante e
  non il segnale, ma non lo garantisce.
- Il pericolo è il consueto collasso (embedding costanti, energia bassa
  ovunque), e la difesa dei sistemi reali è l'asimmetria fra i due rami,
  composta da tre componenti: EMA, stop-gradient e predictor su un solo ramo.
  All'EMA si può rinunciare a certe condizioni: SimSiam la toglie senza
  collassare, perdendo qualche punto di accuratezza, mentre BYOL senza EMA
  collassa, a meno di accelerare il predictor. Stop-gradient e predictor sono
  invece necessari insieme: in SimSiam togliere l'uno o l'altro provoca il
  collasso {cite}`chen2021exploring,tian2021understanding`. Nella mini-JEPA a
  decidere è lo stop-gradient (se lo si toglie insieme all'EMA, il sistema
  collassa), mentre il ruolo del predictor non si vede. L'alternativa senza
  asimmetria è la regolarizzazione esplicita sul modello di VICReg, che
  mantiene la varianza di ogni componente sopra una soglia e penalizza le
  covarianze fuori diagonale.
- I-JEPA {cite}`assran2023self` (CVPR 2023): un ViT predice, a partire dal
  contesto, le rappresentazioni di quattro blocchi mascherati, senza
  augmentation costruite a mano. Con l’1% delle etichette di ImageNet supera i
  metodi che ricostruiscono i pixel (73,3% contro il 71,5% di MAE), con oltre
  dieci volte meno calcolo. Il risparmio non deriva da un costo per
  iterazione più basso: il singolo passo è più pesante del 7%, ma i passi
  sono cinque volte meno, e il fattore dieci confronta due addestramenti
  completi, non due iterazioni.
- V-JEPA {cite}`bardes2024revisiting` estende lo schema al video, con maschere
  a blocchi contigui estesi su tutta la clip, che coprono in media il 90%, e
  con una loss $L_1$. V-JEPA 2 {cite}`assran2025vjepa` scala a oltre un milione
  di ore di video. La variante V-JEPA 2-AC, con meno di 62 ore di video DROID
  privi di annotazioni su compito, ricompensa ed esito, ma con le azioni
  registrate, ottiene una pianificazione robotica zero-shot su bracci Franka,
  in due laboratori i cui ambienti non compaiono nei dati di addestramento.
  Pianifica minimizzando sulle azioni la distanza $L_1$ fra la rappresentazione
  predetta e quella dell'immagine-obiettivo: il successo va dal 25% al 100% a
  seconda del compito, su venti prove per compito, con 16 secondi di calcolo
  per azione.
- I risultati a rete congelata vanno letti insieme al protocollo. La sonda è
  un *attentive probe* (in V-JEPA 2, quattro blocchi transformer), quindi i
  risultati misurano quanto l'informazione sia estraibile, non quanto il
  modello «capisca».
- Le famiglie di auto-supervisione, classificate secondo dove avviene la
  previsione, sono tre: generativa (si ricostruisce il dato: BERT, MAE),
  contrastiva (si avvicinano le coppie compatibili e si allontanano le
  altre: CLIP) e predittiva nello spazio latente (JEPA). Il criterio è
  diverso da quello del capitolo sull'auto-supervisione, che classifica
  secondo ciò che impedisce il collasso e ottiene quattro famiglie: le due
  classificazioni non si contraddicono, ma si incrociano. Il confronto fra
  generare e predire nello spazio delle rappresentazioni è ancora aperto, e
  la {doc}`sezione sui simulatori </WorldModels/simulatori-e-dibattito>`
  discute la posizione opposta.
```

`````

Il braccio robotico riceve il compito come un'immagine-obiettivo, e non come
una ricompensa da massimizzare. L’{doc}`inferenza attiva
</WorldModels/inferenza-attiva>` porta questa scelta fino in fondo, e scrive
le preferenze dell'agente dentro il modello stesso.
