---
titolo_ricerca: "Modelli latenti e inferenza variazionale"
descrizione: "L'idea di spiegare il visibile con variabili nascoste, il prezzo
  da pagare (una somma impossibile da fare) e le quattro macchine che la usano."
---
# Modelli latenti e inferenza variazionale

```{image} ../figures/aperture/modelli-latenti.png
:class: pt-apertura only-light
:width: 100%
:alt: Una mano regge dall'alto la croce di un burattinaio, e con i fili muove insieme quattro marionette.
```

```{image} ../figures/aperture/modelli-latenti-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una mano regge dall'alto la croce di un burattinaio, e con i fili muove insieme quattro marionette.
```

In una scuola preparatoria inglese, trentatré ragazzi sostengono gli esami di
quattro materie: le materie classiche, il francese, l’inglese e la matematica.
I loro voti si somigliano: chi va bene in una materia tende ad andare bene
anche nelle altre, e questa tendenza si può misurare.

Per misurarla si prendono due materie e si confrontano le due graduatorie
della classe. Quanto vanno d’accordo lo dice un numero, la correlazione, che
vale 1 se le due graduatorie sono identiche, 0 se non hanno alcun legame l’una
con l’altra, e scende sotto zero quando chi sale in una scende nell’altra.
Charles Spearman calcola questo numero per ogni coppia di materie e poi, per
ciascuna materia, la media dei tre confronti con le altre tre: ottiene 0,77
per le materie classiche, 0,72 per il francese, 0,70 per l’inglese e 0,67 per
la matematica {cite}`spearman1904general`. Sono valori alti, ma fin qui non
sorprendono: uno studente bravo tende a esserlo in tutte le materie.

Spearman passa poi a una prova di genere diverso, estranea alla scuola: mette
gli stessi ragazzi davanti a due suoni quasi identici e chiede quale dei due
sia più acuto. È un compito per l’orecchio, in cui lo studio non aiuta: non si
può copiare né ripassare la sera prima, e l’unico allenamento che conta è
quello musicale. Le correlazioni di questa prova con le quattro materie
seguono lo stesso ordine di prima: 0,60 con le materie classiche, 0,56 con il
francese, 0,45 con l’inglese e 0,39 con la matematica. Sono correlazioni
grezze, calcolate su tutta la scuola; se si considerano soltanto i ventidue
ragazzi che studiavano musica, crescono tutte, e l’ordine resta identico.

Distinguere due note non ha niente in comune con declinare *rosa* o con
risolvere un’equazione. Eppure chi riesce meglio in una di queste prove tende a
riuscire meglio anche nelle altre, e l’ordine delle materie, dalle classiche
alla matematica, resta sempre lo stesso. Nel 1904 Spearman propone questa
spiegazione: sotto tutte queste prove c’è una quantità sola, che nessuno ha
misurato e che nessuno misurerà mai, e il risultato di ogni prova è quella
quantità più uno scarto proprio della prova. In altri termini, [le materie non
si somigliano per un legame diretto fra loro: si somigliano perché dipendono
tutte dalla stessa quantità]{.pt-matita}.

Se quella quantità esista davvero, e che cosa sia, è oggetto di una
discussione che dura da oltre un secolo. Qui non occorre prendere posizione,
perché interessa il ragionamento di Spearman e non la sua conclusione, e il
ragionamento è sopravvissuto alla discussione. La quantità nascosta ha preso
il nome di **variabile latente** (dal latino *latere*, «stare nascosto»).
Per sostenere la sua tesi Spearman inventa anche lo strumento matematico che
traduce questo ragionamento in calcoli, e che oggi si chiama **analisi
fattoriale**. In questo modello ogni voto è la quantità nascosta moltiplicata
per un peso proprio della materia, più uno scarto. È il capostipite dei
modelli a variabile latente continua, e ne è anche la versione più semplice,
perché fra la quantità nascosta e i voti osservati ci sono soltanto
moltiplicazioni e somme.

Resta da chiarire l’altra metà del titolo. L’**inferenza** è il procedimento
con cui si risale dalle osservazioni, i voti di quei ragazzi, alla causa
nascosta, la quantità che nessuno ha misurato. Nel deep learning la parola
indica quasi sempre un’operazione molto più modesta, cioè la risposta di un
modello già addestrato, e chi è abituato a quel significato deve qui metterlo
da parte. Il risultato di un’inferenza non è un numero ma una distribuzione,
cioè l’insieme delle cause possibili, ciascuna con il proprio grado di
credibilità. L’aggettivo **variazionale** indica il modo in cui la si
calcola: invece di ricavare esattamente questa distribuzione, se ne cerca la
migliore approssimazione fra le distribuzioni di una forma fissata in
anticipo, ad esempio fra tutte le curve a campana.

## La mossa: spiegare il visibile con l’invisibile

Chi vuole costruire un modello che genera dati nuovi ha davanti un compito
scoraggiante: scrivere una formula per la probabilità di un dato. Quanto è
probabile *questa* fotografia?

La domanda sembra strana, perché una fotografia o c’è o non c’è. La
probabilità di un dato, però, indica quanto ci si aspettava di vedere un dato
fatto così. Ad esempio, la foto di un gatto nero su un muro è probabile; la
stessa foto con il muro fatto di puntini colorati a caso non lo è. Un modello
che sa rispondere a questa domanda sa anche generare, perché sapere quali
immagini ci si aspetta di vedere equivale a sapere quali produrre.

Nessuno sa scrivere quella formula. Anzitutto il dato è enorme: una fotografia
di $300 \times 300$ pixel, che è un formato piccolo, contiene novantamila
pixel, e ciascuno richiede tre numeri, per il rosso, il verde e il blu, cioè
duecentosettantamila numeri in tutto. Inoltre le parti del dato sono legate
fra loro in modi difficili da descrivere: due pixel vicini hanno quasi sempre
lo stesso colore, tranne sui contorni, e la posizione dei contorni dipende da
che cosa c’è nella foto.

Il modello a variabile latente aggira l’ostacolo cambiando la domanda:
[invece di descrivere il dato, descrive come è nato]{.pt-matita}. Prima si
campiona una grandezza che non si vede, la causa nascosta $\mathbf{z}$, da una
distribuzione semplice scelta in anticipo, il **prior** $p(\mathbf{z})$; poi,
a partire da essa, si campiona il dato $\mathbf{x}$. Il modello si scrive
quindi in due parti, entrambe semplici, e la complessità che si vede nei dati
nasce dal fatto che la prima delle due resta sempre nascosta.

`````{tab} Elementare

In un cassetto ci sono due sacchetti di biglie. In uno le biglie sono piccole,
di circa 12 millimetri, e variano di un paio di millimetri da una all’altra;
nell’altro sono grandi, di circa 20 millimetri, anche loro con una certa
variazione. Peschi a occhi chiusi: prima lanci una monetina, che decide il
sacchetto, poi prendi una biglia da quel sacchetto e ne misuri il diametro.
Annoti soltanto la misura: non guardi mai da quale sacchetto venisse la
biglia, e non lo scrivi da nessuna parte.

Dopo mille pescate disegni l’istogramma delle misure, cioè il grafico che
indica, per ogni misura, quante biglie hanno avuto quella misura. Il grafico
non ha una gobba sola, ma due, una intorno a 12 e una intorno a 20, con un
avvallamento in mezzo. Eppure le misure di ciascun sacchetto, prese da sole,
avevano una forma semplicissima, con una gobba sola. Nessuno ha voluto quella
forma complicata, a due gobbe: è comparsa perché una parte della storia, cioè
il sacchetto da cui veniva ogni biglia, è rimasta nascosta.

Se a ogni pescata qualcuno ti dicesse da quale sacchetto viene la biglia,
calcolare quanto è probabile la sua misura sarebbe facilissimo: guardi il
sacchetto, conosci la sua gobba e hai la risposta. Poiché questa informazione
manca, per sapere quanto è probabile una biglia devi considerare tutti i
sacchetti da cui poteva venire. Con due sacchetti i calcoli sono due, e si
fanno a mente.

Nei casi che ci interessano i sacchetti sono infiniti. Immaginali allineati
lungo un righello, uno per ogni punto: si sorteggia un punto del righello, e
una regola dice intorno a quale misura stanno le biglie del sacchetto che si
trova lì. Il sorteggio non tratta tutti i punti allo stesso modo: quelli
vicini al centro escono spesso, quelli lontani quasi mai, secondo una
preferenza che decidiamo noi prima di cominciare. Quella preferenza è il
prior.

Nella realtà nessuno ti mostra i sacchetti. Torna ai due del cassetto e rendili
più simili: le biglie piccole restano di 12 millimetri, le grandi scendono a
14, con la stessa variazione di prima. L’istogramma ha una gobba sola, e
guardandolo non diresti mai che i sacchetti erano due. Sei tu, quindi, a
supporre i sacchetti, perché con questa ipotesi i calcoli diventano più
semplici; ma è una scommessa, e può anche non riuscire.

`````

`````{tab} Superiore

Un modello a variabile latente non definisce direttamente $p(\mathbf{x})$:
definisce una distribuzione congiunta sulle variabili osservate e su quelle
non osservate, e ottiene la distribuzione del dato **marginalizzando** la
congiunta, cioè sommando su tutti i valori che la variabile latente può
assumere:

$$
p_\theta(\mathbf{x}) = \int p_\theta(\mathbf{x} \mid \mathbf{z})\, p(\mathbf{z})\, \mathrm{d}\mathbf{z},
$$

dove $\mathbf{x}$ è il dato osservato, $\mathbf{z}$ la variabile latente,
$p(\mathbf{z})$ il prior (la distribuzione da cui si campiona $\mathbf{z}$,
scelta da noi e di solito molto semplice),
$p_\theta(\mathbf{x} \mid \mathbf{z})$ la verosimiglianza del dato
condizionata alla variabile latente e $\theta$ i parametri del modello
generativo. Quando $\mathbf{z}$ è discreta, l’integrale diventa una somma.

Il caso discreto è già stato incontrato nella mistura di gaussiane della
{doc}`sezione su riduzione e clustering
</MachineLearning/riduzione-clustering>`: lì la componente da cui proviene
l’esempio, $z \in \{1, \dots, K\}$, è introdotta proprio con il nome di
variabile latente. Ogni componente ha un peso, $p(z = k) = \pi_k$, e una
distribuzione gaussiana, $p(\mathbf{x} \mid z = k) = \mathcal{N}(\mathbf{x};
\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$, dove $\boldsymbol{\mu}_k$ è il
centro della componente $k$ e $\boldsymbol{\Sigma}_k$ la sua covarianza. La
densità osservata

$$
p(\mathbf{x}) = \sum_{k=1}^{K} \pi_k\,
\mathcal{N}(\mathbf{x};\, \boldsymbol{\mu}_k,\, \boldsymbol{\Sigma}_k)
$$

può essere multimodale pur essendo composta di sole componenti unimodali: con
$K = 2$ può essere bimodale, ma le due mode non sono garantite, e la soglia
oltre la quale compaiono si calcola. Due
componenti di ugual peso e ugual larghezza producono due mode soltanto se i
loro centri distano più di due deviazioni standard; a distanza esattamente due
la cima è piatta, con derivata seconda nulla, e sotto quella soglia la densità
torna unimodale, pur restando una mistura.

Il caso continuo generalizza la stessa costruzione. Consideriamo $p(\mathbf{z})
= \mathcal{N}(\mathbf{0}, \mathbf{I})$ e $p_\theta(\mathbf{x} \mid \mathbf{z})
= \mathcal{N}\big(\mathbf{x};\, f_\theta(\mathbf{z}),\, \sigma^2
\mathbf{I}\big)$, dove $f_\theta$ è una rete neurale e $\sigma^2$ la varianza
del rumore aggiunto dal decoder (da non confondere con la varianza della zona
proposta dall’encoder, che comparirà nella sezione sul salto probabilistico).
Allora $p_\theta(\mathbf{x})$ è una mistura infinita di gaussiane sferiche, i
cui centri sono le uscite della rete e i cui pesi sono dati dal prior. Una rete
deterministica e due gaussiane elementari bastano quindi a descrivere una
distribuzione che non si saprebbe scrivere in forma chiusa.

Quando $f_\theta$ è affine, cioè
$f_\theta(\mathbf{z}) = \mathbf{W}\mathbf{z} + \boldsymbol{\mu}$ con
$\mathbf{z}$ di dimensione $L$, il modello diventa la **PCA probabilistica**
(*probabilistic PCA*) di Tipping e Bishop {cite}`tipping1999probabilistic`, e
la stima di massima verosimiglianza ha forma chiusa. Siano
$\lambda_1 \ge \dots \ge \lambda_D$ gli autovalori della covarianza dei dati,
$\mathbf{U}_L$ la matrice dei primi $L$ autovettori e
$\boldsymbol{\Lambda}_L$ la matrice diagonale dei primi $L$ autovalori;
allora

$$
\mathbf{W}_{\mathrm{ML}} = \mathbf{U}_L \big(\boldsymbol{\Lambda}_L - \sigma^2 \mathbf{I}\big)^{1/2} \mathbf{R},
\qquad
\sigma^2_{\mathrm{ML}} = \frac{1}{D - L} \sum_{i = L + 1}^{D} \lambda_i,
$$

dove $D$ è la dimensione del dato e $\mathbf{R}$ una qualunque matrice
ortogonale $L \times L$. Poiché $\mathbf{W}$ è determinata solo a meno della
rotazione $\mathbf{R}$, la soluzione individua il sottospazio generato dalle
prime $L$ componenti principali, ma non le singole direzioni. La stima della
varianza del rumore è la media degli autovalori scartati. Se invece $\sigma^2$
è fissata a mano, e si prende $\mathbf{R} = \mathbf{I}$, la colonna di
$\mathbf{W}$ che corrisponde a un autovalore non superiore a $\sigma^2$ resta
nulla. Lo stesso fenomeno tornerà nella sezione sul salto probabilistico, dove
servirà a spiegare il collasso della posterior.

Nel limite $\sigma^2 \to 0$ la ricostruzione si riduce alla proiezione
ortogonale, cioè alla PCA della sezione su riduzione e clustering, e la
variabile latente fa da sistema di coordinate sul sottospazio.

Se si cambia l’ipotesi sul rumore, passando da una sola varianza per tutte le
componenti osservate a una varianza per ciascuna, si ottiene l’analisi
fattoriale; con un solo fattore, è il modello di Spearman: una quantità comune
a tutte le prove più uno scarto proprio di ciascuna. La struttura resta la
stessa, ma al posto della rete neurale c’è una moltiplicazione di matrici. Già
nel lavoro del 1904 Spearman stima, prova per prova, il rapporto fra lo scarto
e la quantità comune. Per farlo usa le correlazioni corrette per l’errore di
misura, e non quelle grezze calcolate su tutta la scuola: per le materie
classiche lo scarto sta alla quantità comune come 1 sta a 99, per la
matematica come 26 sta a 74. Più
tardi sono venute la forma a più fattori e la sua stima a massima
verosimiglianza; l’idea, invece, è già quella di Spearman.

`````

```{figure} ../figures/due-gobbe-da-due-campane.svg
:name: fig-due-gobbe
:alt: "Due riquadri affiancati. A sinistra, sotto il titolo «i due sacchetti, uno per volta», due campane distinte sullo stesso asse dei millimetri: una centrata su 12 e intestata «le piccole», una centrata su 20 e intestata «le grandi». Una freccia porta al riquadro di destra, intestato «i due insieme, sacchetto non scritto», dove una curva sola, che è la somma delle due, ha due gobbe della stessa altezza, una su 12 e una su 20, con un avvallamento segnato a 16."
:width: 100%

Da pezzi semplici nasce un risultato complicato. A sinistra le due gobbe, una
per sacchetto (cioè una per componente della mistura), ciascuna con peso pari
a metà, perché da ciascun sacchetto viene metà delle pescate; a destra la loro
somma, cioè la curva che si misura quando il sacchetto non si guarda mai. Se i
due sacchetti si somigliassero abbastanza, la gobba tornerebbe una sola. Le
curve sono lisce perché rappresentano la forma verso cui tende l’istogramma
quando le pescate sono moltissime.
```

La {numref}`fig-due-gobbe` mostra anche perché questo modo di procedere
conviene. Chi volesse descrivere la curva di destra senza sapere dei sacchetti
dovrebbe inventare una formula per una curva a due gobbe; a noi, invece, sono
bastate due gobbe semplici e la regola con cui si sceglie il sacchetto. In
matematica queste gobbe semplici si chiamano gaussiane, e «campana» è il nome
comune della loro forma. Alcune gaussiane e una regola che sceglie fra loro
formano una mistura di gaussiane: la stessa della {doc}`sezione su riduzione e
clustering </MachineLearning/riduzione-clustering>`, dove la variabile latente
era la componente da cui proveniva un esempio.

## Il prezzo: la somma che non si può fare

Spiegare il dato con una causa nascosta, però, porta con sé un problema di
calcolo.

```{figure} ../figures/modello-latente-generare-e-inferire.svg
:name: fig-modello-latente
:alt: "Due riquadri collegati da due frecce. Nel riquadro in alto, intestato «quello che non si vede», una curva a campana con tre punti sorteggiati sotto di essa e la scritta «z: una nuvola semplice, scelta da noi». Nel riquadro in basso, intestato «quello che si vede», diciotto punti sparsi in modo irregolare e la scritta «x: i dati veri, sparsi come capita». Una freccia continua scende dal riquadro di sopra a quello di sotto, etichettata «generare, un passaggio della rete»; una freccia tratteggiata risale da quello di sotto a quello di sopra, etichettata «risalire, da quale punto sarà venuto?»."
:width: 88%

Le due direzioni della stessa freccia. Scendere è facile: si campiona un punto
nel riquadro in alto e gli si applica la regola che porta al dato. Risalire,
cioè chiedersi da quale punto del riquadro in alto possa essere venuto un dato
che si ha in mano, è la parte difficile. Le due lettere del disegno hanno il
significato consueto: z è la causa nascosta, x il dato che si vede.
```

La freccia tratteggiata della {numref}`fig-modello-latente`, quella che risale
dal dato alla causa, è difficile da percorrere per due ragioni diverse, e
ciascuna si affronta con uno strumento distinto: la prima con un limite
inferiore al posto del valore esatto, la seconda con una rete che indica in
quale zona cercare la causa.

La prima difficoltà è la somma. Per sapere quanto è probabile un dato bisogna
considerare tutti i valori che la causa nascosta poteva assumere e sommare
quanto ciascuno di essi spiega il dato, pesando ogni valore con la sua
probabilità. Con due sacchetti scelti lanciando una monetina gli addendi sono
due, ciascuno con peso un mezzo.

La causa nascosta dei modelli che seguono, però, è un vettore di $L$ numeri
reali: per comprimere una cifra scritta a mano si userà $L = 8$, e si vedrà
che la rete non li adopera nemmeno tutti. Poiché ciascun numero può assumere
qualunque valore reale, la somma diventa un integrale su tutti i valori
possibili.

Un integrale si sa calcolare quando la funzione da integrare è semplice, e qui
non lo è: il legame fra $\mathbf{z}$ e $\mathbf{x}$ passa per una rete neurale
$f_\theta$, non lineare e con migliaia di parametri, e l’integrale non ha una
formula chiusa. Resta il calcolo numerico, che valuta la funzione su una
griglia di punti; ma i punti della griglia si moltiplicano a ogni dimensione
in più. Ad esempio, se lungo un asse ne bastassero dieci, con due assi ne
servirebbero cento, e con otto assi cento milioni.

La seconda difficoltà è più sorprendente: [nemmeno la stima Monte Carlo
funziona]{.pt-matita}. La soluzione più ovvia è campionare dal prior alcuni
valori $\mathbf{z}^{(1)}, \dots, \mathbf{z}^{(S)}$, calcolare per ciascuno
quanto spiega il dato, cioè $p_\theta(\mathbf{x} \mid \mathbf{z}^{(s)})$, e
farne la media. In media questa stima è corretta, e in poche dimensioni
funziona. Quando $L$ cresce, però, quasi tutti i valori campionati danno a
$p_\theta(\mathbf{x} \mid \mathbf{z})$ un valore trascurabile, e la media è
dominata dai pochissimi valori che cadono nella zona giusta, e che si
estraggono di rado. Se mancano dal campione, la stima è molto più bassa del
vero; se compaiono, schizza verso l’alto; e ripetendo il campionamento cambia
ogni volta. La stima ha quindi una varianza enorme e, in scala logaritmica, è
sistematicamente troppo bassa. La {doc}`sezione sul salto probabilistico
</ModelliLatenti/il-salto-probabilistico>` misura questo fenomeno.

## La stessa idea, dentro quattro macchine

Il modello a variabile latente compare in quattro capitoli, che lo usano senza
derivarlo. Hai già incontrato i primi due: i {doc}`codec
neurali </Audio/codec-neurali>`, che riducono il suono a una sequenza di
simboli, e il {doc}`reinforcement learning offline
</DeepReinforcementLearning/offline-rl>`, dove lo stesso modello stabilisce
quali azioni somigliano a quelle già viste. Gli altri due vengono più avanti:
la generazione di immagini di Stable Diffusion e i modelli del mondo. La
sezione sul {doc}`latente che si usa </ModelliLatenti/il-latente-che-si-usa>`
li riprende uno per uno, alla luce del modello costruito nel capitolo.

Il {doc}`capitolo sulla verosimiglianza esatta
</VerosimiglianzaEsatta/overview>` collocherà poi questa famiglia di modelli
rispetto alle altre, ordinando i modelli generativi incontrati fino a quel
punto secondo quanto ciascuno sa dire della verosimiglianza
$p_\theta(\mathbf{x})$, cioè di quanto il modello si aspettava di vedere il
dato.

Quando la causa nascosta passa per una rete neurale, come nel modello
costruito nel capitolo, la verosimiglianza si sa calcolare solo per difetto:
si ottiene un valore che sta di sicuro sotto quello vero. La mistura di
gaussiane, la PCA probabilistica e l’analisi fattoriale, dove la causa assume
pochi valori oppure il legame è lineare, danno invece la verosimiglianza
esatta, perché in quei casi l’integrale ha forma chiusa. Nel caso della rete
neurale si sa con precisione di che cosa è fatto il divario fra il valore
calcolato e quello vero, e a modello addestrato lo si può stimare a parte, con
un calcolo più costoso. La sezione sul salto probabilistico spiega perché ci
si debba accontentare del valore per difetto, e perché convenga farlo.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Si spiega il visibile con l’invisibile: prima si sorteggia una causa
  nascosta, poi a partire da quella si sorteggia il dato. La causa nascosta si
  chiama variabile latente.
- Il vantaggio è che da pezzi semplici nasce un risultato complicato: due
  sacchetti con una gobba ciascuno, se le loro misure tipiche sono abbastanza
  lontane, producono un istogramma a due gobbe, senza che nessuno abbia dovuto
  descrivere quella forma.
- Lo svantaggio è che per sapere quanto è probabile un dato bisogna
  considerare tutte le cause nascoste possibili, e quando sono tante il calcolo
  non si riesce a fare. Non ci si riesce nemmeno estraendo a sorte alcune
  cause, perché quasi tutte quelle estratte spiegano malissimo il dato.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un modello a variabile latente definisce $p_\theta(\mathbf{x}) = \int
  p_\theta(\mathbf{x} \mid \mathbf{z})\, p(\mathbf{z})\, \mathrm{d}\mathbf{z}$:
  il prior e la verosimiglianza condizionale sono semplici, mentre la marginale
  può essere arbitrariamente complicata.
- Con $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ e
  $p_\theta(\mathbf{x} \mid \mathbf{z}) = \mathcal{N}(\mathbf{x};
  f_\theta(\mathbf{z}), \sigma^2 \mathbf{I})$ si ottiene una mistura infinita
  di gaussiane, centrate nei punti $f_\theta(\mathbf{z})$. La mistura finita di
  gaussiane della {doc}`sezione su riduzione e
  clustering </MachineLearning/riduzione-clustering>` è lo stesso oggetto con
  $\mathbf{z}$ discreta; con $f_\theta$ affine si ottiene la PCA
  probabilistica, e l’analisi fattoriale ne è la variante con una varianza del
  rumore propria di ciascuna componente osservata.
- Con $f_\theta$ non lineare la marginale diventa intrattabile: non ha forma
  chiusa, e la stima Monte Carlo dal prior ha una varianza che esplode al
  crescere della dimensione di $\mathbf{z}$, perché quasi tutti i campioni
  cadono dove $p_\theta(\mathbf{x} \mid \mathbf{z})$ è trascurabile. Con
  $\mathbf{z}$ discreta e pochi valori possibili, o con $f_\theta$ affine,
  l’integrale ha forma chiusa: la mistura, la PCA probabilistica e l’analisi
  fattoriale danno la marginale esatta.
- Negli altri casi si rinuncia al valore esatto di
  $\log p_\theta(\mathbf{x})$ e se ne ottimizza un limite inferiore, che
  richiede un secondo modello (l’encoder) ma rende il problema trattabile.
```

`````

## Comprimere, ricostruire, usare

Il capitolo prosegue in tre sezioni, e ciascuna affronta una parte del
problema. La prima parte dalla strada più breve, l’autoencoder: una rete che
impara a comprimere un dato in un codice e a ricostruirlo, senza alcun
riferimento alla probabilità. L’autoencoder funziona benissimo per comprimere
e fallisce quando deve generare, e le ragioni di quel fallimento mostrano nel
modo più chiaro che cosa manca.

La seconda sezione è il cuore del capitolo: tratta la verosimiglianza
intrattabile e il limite inferiore che la sostituisce, l’ELBO. La sigla viene
dalle iniziali inglesi di *evidence lower bound*, «limite inferiore
sull’evidenza», dove evidenza è il nome tecnico della verosimiglianza
$p_\theta(\mathbf{x})$. L’ELBO si scrive come somma di due termini: uno premia
le ricostruzioni fedeli, l’altro penalizza i codici troppo lontani dal prior.
Insieme all’ELBO arriva la riparametrizzazione, che riscrive il campionamento
all’interno della rete in modo che il gradiente possa attraversarlo. Il
modello che ne risulta è l’autoencoder variazionale, in sigla VAE.

La terza sezione mostra che cosa si fa con il latente una volta appreso: il
$\beta$-VAE, che dà più peso al secondo termine e con cui si è sperato di
tenere separati gli aspetti di cui il dato è fatto (la luce, l’inclinazione,
il soggetto); il VQ-VAE, il cui latente è fatto di simboli invece che di
numeri; e i quattro capitoli in cui il modello è all’opera.
