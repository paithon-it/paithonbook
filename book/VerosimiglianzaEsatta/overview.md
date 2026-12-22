---
titolo_ricerca: "Modelli a verosimiglianza esatta: autoregressivi e flow"
descrizione: "Che cosa vuol dire calcolare la probabilità esatta di un dato, che
  cosa costa, e i due meccanismi che lo permettono: modelli autoregressivi e
  flussi."
---
# Modelli a verosimiglianza esatta

```{image} ../figures/aperture/verosimiglianza-esatta.png
:class: pt-apertura only-light
:width: 100%
:alt: Una bilancia a due piatti pesa un piccolo quadro contro una pila di pesi.
```

```{image} ../figures/aperture/verosimiglianza-esatta-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una bilancia a due piatti pesa un piccolo quadro contro una pila di pesi.
```

Il generatore di volti del {doc}`capitolo sulle GAN </GAN/overview>` produce
senza sosta ritratti di persone che non esistono. Proviamo a fargli una domanda
diversa da tutte quelle che gli abbiamo fatte finora. Non gli chiediamo più
«fammi un volto», ma «prendi *questa* fotografia, esaminala e dimmi quanto è
probabile che una fotografia come questa provenga dal mondo di immagini che hai
imparato a imitare».

A questa domanda, però, il generatore non sa rispondere: ha imparato a produrre
immagini, non a valutarle. Il numero che misura quanto un dato è plausibile non
compare in nessun punto del suo addestramento, e dai suoi pesi non c'è modo di
ricavarlo.

Nel {doc}`capitolo sui modelli di diffusione </ModelliDiffusione/overview>`,
appena concluso, la situazione è un passo più avanti: quel numero esiste, ma non
è la grandezza che il modello ottimizza. In teoria il modello ottimizza un
limite inferiore, cioè una stima prudente che sta sotto il valore vero; in
pratica non ottimizza neppure quello, ma una sua versione ripesata, che produce
campioni migliori e non è più un limite.

La terza risposta viene da una famiglia di modelli in cui quel numero è esatto
per costruzione, e la rete lo calcola di solito con un solo passaggio. Il
numero serve a tre scopi: comprimere i dati senza perdita, scegliere l'ipotesi
più probabile fra diverse alternative (ad esempio la trascrizione più
plausibile di una frase registrata) e accorgersi che un dato non somiglia a
quelli su cui il modello è stato addestrato. Per questi scopi la famiglia è
rimasta in uso anche negli anni in cui la diffusione la superava nettamente
nella qualità delle immagini generate.

## La parola, prima della mappa

La parola verosimiglianza è già comparsa nei {doc}`richiami di probabilità e
statistica
</Matematica/probabilita-statistica>`, dove serviva a scegliere i parametri.
Lì i dati erano fissati, e la verosimiglianza misurava quanto fosse probabile
ciò che si era osservato con un certo modello; per questo la si considerava una
funzione dei parametri $\theta$. Qui la si considera dal lato opposto. Fissato
il modello $p_\theta$, la **verosimiglianza** (*likelihood*) di un dato
$\mathbf{x}$ è il numero $p_\theta(\mathbf{x})$ che il modello gli assegna, e
risponde alla domanda «quanto mi aspettavo di vedere un dato così?». Il numero
è alto se il dato è del tipo che il modello si aspetta, basso se il dato lo
coglie di sorpresa.

In sostanza questo numero è un punteggio, ma, a differenza dell'energia del
{doc}`capitolo sui
modelli a energia </ModelliEnergia/overview>`, è **normalizzato**: sommato su
tutti i dati possibili, dà uno. Quando il dato è fatto di numeri continui la
somma diventa un integrale, e $p_\theta$ prende il nome di densità. La densità
è l'altezza di una curva più che una probabilità, e può anche superare uno;
ciò che vale uno è l'area sotto la curva.

[Tutta la difficoltà sta nel vincolo che la somma valga uno]{.pt-matita}, ed è
questo vincolo a legare i modelli a verosimiglianza esatta ai modelli a energia.
Normalizzare un punteggio vuol dire dividerlo per la somma dei punteggi di tutti
i dati possibili, e quella somma non si può calcolare: il capitolo sui modelli a
energia mostrerà quanto il calcolo sia fuori portata. Restano allora due strade.
La prima rinuncia alla normalizzazione e lavora lo stesso con punteggi non
normalizzati, come faranno i modelli a energia; la seconda progetta il modello
in modo che sia normalizzato per costruzione, senza mai calcolare quella somma.
La seconda è la strada della verosimiglianza esatta.

## La mappa

Le famiglie di modelli generativi sono cinque: i {doc}`modelli latenti
</ModelliLatenti/overview>`, le GAN, la diffusione, i modelli a verosimiglianza
esatta e quelli a energia. [Il criterio con cui le ordiniamo qui è uno solo: il
rapporto che il modello ha con la probabilità del dato]{.pt-matita}. È una
classificazione fra le tante possibili: le {doc}`quattro famiglie
</AutoSupervisione/famiglie>` dell'auto-supervisione, ad esempio, si ordinano
secondo un'altra domanda, cioè
secondo il modo in cui ciascuna impedisce la risposta vuota. Se invece ci si
chiede quale rapporto abbia il modello con la probabilità del dato, le risposte
che contano sono soltanto tre.

La prima risposta è che il modello non dispone affatto di quel numero. È il
caso delle GAN, che definiscono una **densità implicita** (*implicit density*):
il modello sa produrre campioni e nient'altro, e la densità $p(\mathbf{x})$ non
compare in nessuna delle sue formule.

La densità, del resto, può anche non esistere. Accade, ad esempio, quando il
generatore parte da un latente fatto di meno numeri di quanti ne contenga
un'immagine: allora le immagini che produce stanno tutte su una varietà di
dimensione più bassa, cioè su una superficie senza spessore dentro lo spazio
delle immagini. Su una superficie senza spessore non si può definire una
densità, che è una probabilità per unità di volume. La {doc}`sezione
sull'addestramento avversario </GAN/come-funziona>` incontra lo stesso fatto
quando il duello fra generatore e discriminatore si inceppa.

Generando molti campioni e misurandoli si possono comunque stimare alcune
proprietà del modello: è ciò che fa il FID, che confronta le statistiche di un
grande insieme di immagini generate con quelle di un grande insieme di immagini
vere. In questo modo, però, non si stima la probabilità di un singolo dato.

La seconda risposta è che il modello dispone di quel numero, ma solo in forma
approssimata. La probabilità compare nelle sue formule, eppure ciò che il
modello ottimizza e sa restituire è un surrogato. I VAE, gli autoencoder
variazionali del capitolo sui modelli latenti, forniscono un limite inferiore,
l’{doc}`ELBO </ModelliLatenti/il-salto-probabilistico>` (il limite inferiore
sull'evidenza, cioè sulla verosimiglianza): si sa che il valore vero sta più in
alto, ma non di quanto. I modelli a energia forniscono il punteggio a meno di
una costante che nessuno conosce: un punteggio così basta per stabilire quale
di due dati è più plausibile, ma non per dire quanto è probabile ciascuno.

I modelli di diffusione, infine, si addestrano su una versione ripesata dello
stesso tipo di limite. Nella loro formulazione continua il valore esatto si può
ottenere {cite}`song2021score`, ma per ottenerlo occorre risolvere un'equazione
differenziale e stimare per campionamento un termine troppo oneroso da
calcolare per intero: è un lavoro che si fa per confrontare i modelli sui dati
di prova, non ogni volta che serve giudicare un'immagine.

La terza risposta è che il modello conosce quel numero esattamente: restituisce
$\log p(\mathbf{x})$, il logaritmo della probabilità del dato, di solito con un
solo passaggio. Si lavora con il logaritmo perché la probabilità di un'immagine
intera è un numero con migliaia di zeri dopo la virgola: il logaritmo lo rende
maneggevole, e inoltre trasforma i prodotti di probabilità in somme.

A questo risultato portano due strade. La prima scrive la probabilità del dato
come prodotto di probabilità condizionate: si considera un valore alla volta, e
a ciascuno si assegna la sua probabilità sapendo quelli che lo precedono. Sono i
modelli autoregressivi, già incontrati sul testo e sull'audio e applicati qui
alle immagini. La seconda costruisce una trasformazione invertibile che porta i
dati su una distribuzione di base nota, di solito una gaussiana, e ricava la
probabilità con un cambio di variabile. È la strada dei **flussi
normalizzanti** (*normalizing flows*); la parola «flusso» è la stessa del
*flusso rettificato*, con cui nel capitolo sui modelli di diffusione si
generano le immagini.

## Il prezzo

[Nessuna delle due strade è priva di costi]{.pt-matita}: in tutte e due, per
ottenere la probabilità esatta bisogna imporre un vincolo sulla forma del
modello, e nei modelli autoregressivi si deve accettare anche una generazione
lenta.

Un modello autoregressivo deve garantire che ogni valore dipenda soltanto da
quelli che lo precedono. Il testo ha un ordine naturale; un'immagine non ce
l'ha, e quindi l'ordine va fissato. Il divieto di dipendere dai valori
successivi va poi imposto dentro una rete convoluzionale, che per sua natura
guarda in tutte le direzioni. Il costo maggiore si presenta durante la
generazione, perché si procede un valore alla volta: una fotografia a colori di
$256 \times 256$ pixel contiene quasi duecentomila valori, e richiede
altrettanti passaggi della rete, eseguiti uno dopo l'altro.

In un flusso il costo è di altra natura. Perché la trasformazione si possa
invertire, ogni suo strato deve essere invertibile, e questo esclude molti
strati di uso comune. Sono esclusi anzitutto quelli che riducono la dimensione,
come il *pooling* e le proiezioni su meno coordinate; poi le attivazioni che
mandano punti diversi nello stesso valore, come la ReLU, che manda a zero tutti
i valori negativi.

Di conseguenza un flusso conserva il numero di coordinate: se riceve un milione
di numeri, ne restituisce un milione. Per lavorare su una rappresentazione più
piccola deve essere preceduto da un compressore, come avviene nella diffusione
latente, e in quel caso la probabilità esatta vale per la versione compressa,
non per l'immagine.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- C'è una domanda a cui il generatore di volti delle GAN non sa rispondere:
  «questa fotografia, quanto è probabile?». Ha imparato a produrre immagini,
  non a giudicarle.
- I modelli si dispongono secondo ciò che sanno dire di quel numero. Le GAN non
  ne sanno dire niente. I modelli latenti e quelli a diffusione sanno dare un
  valore prudente, che sta di sicuro sotto quello vero, senza dire di quanto;
  nel caso della diffusione il valore vero si può anche ottenere, ma con un
  secondo lavoro, lungo e separato. I modelli a energia sanno fare soltanto un
  confronto: dicono quale di due dati è più plausibile, ma non quanto è
  probabile ciascuno, perché al loro punteggio manca una costante che nessuno
  conosce. I modelli a verosimiglianza esatta, infine, conoscono quel numero
  senza approssimazioni.
- Le strade per conoscerlo esattamente sono due. La prima divide il dato in
  pezzetti, li mette in ordine e ne moltiplica le probabilità, ciascuna
  calcolata sapendo i pezzetti che vengono prima, come si fa da sempre con il
  testo. La seconda procede per deformazione: si costruisce una macchina che
  funziona nei due sensi e che porta i dati su una nuvola di forma semplice;
  la probabilità si legge su quella nuvola, tenendo conto di quanto la
  macchina ha stirato o schiacciato lo spazio in quel punto.
- Tutte e due tolgono libertà nel progettare il modello. La prima costringe a
  generare un pezzetto alla volta, e in una fotografia a colori i pezzetti sono
  quasi duecentomila. La seconda vieta di buttare via qualunque cosa, e quindi
  vieta di comprimere.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Asse di classificazione: il rapporto del modello con $p(\mathbf{x})$. Densità
  implicita (GAN: campionamento sì, valutazione no; con un latente di
  dimensione minore del dato la distribuzione sta su una varietà e una densità
  rispetto al volume non esiste); densità esplicita approssimata (VAE: ELBO,
  cioè limite inferiore; EBM: $-E_\theta(\mathbf{x})$ è il logaritmo della
  densità, a meno della costante di normalizzazione, che è ignota; diffusione:
  limite variazionale, ottimizzato in versione ripesata, con il valore esatto
  ottenibile via probability-flow ODE {cite}`song2021score` a costo non
  trascurabile); densità esplicita trattabile (autoregressivi e flussi).
- Autoregressivi: $\log p(\mathbf{x}) = \sum_i \log p(x_i \mid
  \mathbf{x}_{<i})$, ogni fattore una distribuzione normalizzata (una softmax
  su 256 livelli, o una miscela di logistiche discretizzate). Valutazione in un
  passaggio (*teacher forcing*), campionamento in $D$ passaggi sequenziali,
  con $D$ il numero di valori che compongono il dato.
- Flussi: $\log p(\mathbf{x}) = \log p_Z(f(\mathbf{x})) + \log \lvert \det
  \partial f / \partial \mathbf{x} \rvert$, con $f$ invertibile. Con gli strati
  di accoppiamento valutazione e campionamento costano un passaggio
  ciascuno; nei flussi autoregressivi (MAF, IAF) uno dei due ne costa $D$.
  In ogni caso $f$ è vincolata a essere un diffeomorfismo, quindi a conservare
  la dimensione.
- La verosimiglianza esatta impone vincoli sull'architettura (maschere di
  causalità, invertibilità con un determinante trattabile) e, per gli
  autoregressivi, un campionamento sequenziale costoso. Sulla qualità dei
  campioni di immagini la famiglia è rimasta a lungo dietro la diffusione, e
  dal 2025 i flussi autoregressivi a Transformer {cite}`zhai2025tarflow` hanno
  colmato buona parte del divario; la sua utilità per la compressione e la
  valutazione non è mai dipesa dalla qualità dei campioni.
```

`````

## Due meccanismi, e un bilancio

In questo capitolo la sezione {doc}`Un pixel alla volta <pixel-per-pixel>`
tratta le immagini autoregressive: come si stabilisce un ordine su una griglia
di pixel, come si costruisce una convoluzione che guarda soltanto i pixel già
letti, e quale difetto porta con sé questo vincolo, il cosiddetto punto cieco.
La sezione {doc}`I flussi normalizzanti <flussi>` sviluppa la matematica dei
flussi, cioè il cambio di variabile per le densità e il vincolo di
invertibilità. Il cambio di variabile richiede un determinante, il cui costo in
generale cresce come il cubo del numero di coordinate; gli strati di
accoppiamento, però, soddisfano il vincolo di invertibilità con un determinante
il cui logaritmo si riduce a una somma. Infine {doc}`A che
serve saperlo <a-che-serve>` chiude con gli impieghi del numero (comprimere,
scegliere fra ipotesi, riconoscere un dato anomalo), con il fallimento
istruttivo che ha smontato il più ovvio di questi impieghi e con il ponte verso
il *flow matching*, che la diffusione ha già usato.
