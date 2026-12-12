---
titolo_ricerca: "Modelli visione-linguaggio: immagini e parole insieme"
descrizione: "Come un modello può vedere e parlare: far incontrare immagini e
  testo, trasformare l'immagine in una sequenza e unire i due flussi."
---
# Modelli che vedono e parlano

```{image} ../figures/aperture/visione-linguaggio.png
:class: pt-apertura only-light
:width: 100%
:alt: Il quadro di una pipa in una cornice, e accanto un fumetto vuoto.
```

```{image} ../figures/aperture/visione-linguaggio-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Il quadro di una pipa in una cornice, e accanto un fumetto vuoto.
```

Nel 1929 René Magritte dipinge una pipa su fondo chiaro e, sotto, scrive a
mano *Ceci n'est pas une pipe*: questa non è una pipa. La scritta non è un
gioco di parole, perché dice esattamente il vero. Il disegno non è una pipa ma
uno strato di colore steso su una tela, e anche la frase sotto è soltanto una
fila di segni dipinti. Eppure chi guarda il quadro supera senza accorgersene
due confini, quello fra il colore e l'oggetto e quello fra l'oggetto e la
parola: vede una forma, pensa a un oggetto e gli dà un nome.

Per una macchina quel passaggio non è scontato, e per anni le due capacità,
vedere e dare un nome, sono appartenute a due specialità separate. Da una parte
c'erano i programmi che guardano, addestrati ad assegnare una fotografia a una
categoria e a non dire altro; dall'altra i programmi che scrivono, addestrati a
prevedere la parola successiva. Per farli lavorare insieme non basta collegare
una telecamera a un generatore di testo: serve un punto in cui le misure della
luce e le parole di una lingua possano incontrarsi. Oggi si conoscono tre modi
di costruire un punto d'incontro di questo tipo, e da ciascuno è nata una
famiglia di modelli.

## Due materie che non si somigliano

Mettere insieme testo e immagini è un problema di sostanza e non di formato,
perché le due materie da unire hanno natura opposta.

`````{tab} Elementare

Una pagina di libro arriva già divisa in pezzi, che sono le parole. Le parole
di una lingua sono in numero finito, ognuna è un segno che tutti riconoscono, e
gli spazi le separano l'una dall'altra. La frase «Il gatto nero salta sul muro»
è fatta di sei parole per chiunque la legga, sempre le stesse e sempre in
quell'ordine.

Una fotografia, invece, non arriva divisa in pezzi. È un tappeto di puntini
colorati, dodici milioni in uno scatto fatto con il telefono, e ogni puntino
porta tre numeri, uno per il rosso, uno per il verde e uno per il blu. Nel
tappeto nessuna cucitura indica «qui finisce il gatto e comincia il muro»: quel
confine lo vediamo noi, ma nei numeri non è scritto. Se poi sposti il telefono
di due centimetri, tutti i dodici milioni di puntini cambiano valore, anche
se la scena è rimasta la stessa; la frase che la descrive non cambia di una
parola.

Per far lavorare insieme le due materie bisogna quindi fare due scelte:
dividere in «pezzi» anche l'immagine, e decidere in quale punto quei pezzi
incontrano le parole.

`````

`````{tab} Superiore

La prima asimmetria riguarda le unità di cui i due oggetti sono fatti. Un testo
è una sequenza $\mathbf{x} = (x_1, \dots, x_T)$ con $x_t \in V$, dove $V$ è un
vocabolario finito. È dunque un oggetto discreto, ordinato lungo una sola
dimensione e già simbolico, perché le sue unità (parole o pezzi di parola) sono
segni convenzionali, fissati dalla lingua prima di qualunque modello.
Un'immagine è un tensore $\mathbf{I} \in \mathbb{R}^{H \times W \times 3}$,
dove $H$ e $W$ sono l'altezza e la larghezza in pixel e tre è il numero dei
canali di colore. Al contrario del testo, è un oggetto continuo, ordinato lungo
due dimensioni e privo di unità naturali. Il pixel non è un simbolo, e non
esiste una segmentazione canonica del reticolo in parti dotate di senso: la
segmentazione è semmai *l'esito* di un modello, non il suo ingresso.

La seconda asimmetria riguarda la metrica. La distanza $\ell_2$ nello spazio
dei pixel non è invariante rispetto alle trasformazioni che lasciano identico
il contenuto: traslando un'immagine di pochi pixel si può ottenere, rispetto
all'originale, una distanza dello stesso ordine di quella che separa
l'originale da un'immagine qualunque di un'altra scena. Le invarianze che
interessano (rispetto a traslazione, illuminazione, punto di vista e scala)
sono proprio quelle che la distanza fra i pixel non possiede.

Servono quindi due decisioni distinte. La prima riguarda la rappresentazione:
come trasformare l'immagine in una sequenza di vettori di dimensione fissa, in
uno spazio in cui la vicinanza corrisponda alla somiglianza semantica. La
seconda riguarda il punto d'incontro dei due flussi, cioè la profondità del
sistema alla quale l'informazione visiva e quella linguistica smettono di
essere separate.

`````

## Fare dell'immagine una sequenza

La prima delle due decisioni riguarda il modo di dividere l'immagine in unità, e
su questo quasi tutti i sistemi attuali adottano la stessa soluzione: il Vision
Transformer {cite}`dosovitskiy2021image`, descritto nella {doc}`sezione sulle
famiglie di modelli </Transformers/multimodalita>`. L'immagine si divide in
quadrati di lato fisso, le **tessere** (in inglese *patch*; i due termini sono
sinonimi). Ogni tessera diventa un vettore mediante una proiezione lineare, e a
ogni vettore si somma una codifica posizionale, che registra il posto della
tessera nella griglia.

```{figure} ../figures/vit-2020.svg
:name: fig-vit-patch-token
:alt: "Un'immagine viene divisa in una griglia di patch quadrate; ogni patch viene appiattita e proiettata in un vettore, a cui si somma una codifica di posizione che ne registra il posto nella griglia; la sequenza risultante entra in un encoder Transformer come se fosse una frase."
:width: 100%

La codifica posizionale conserva il posto di ogni tessera nella griglia: senza
di essa la sequenza sarebbe un mucchio di tessere, e l'immagine non avrebbe più
un sopra e un sotto. Il token in testa alla fila, `CLS` (il token di classe),
non proviene da nessuna tessera e raccoglie un riassunto dell'immagine intera.
```

A questo punto testo e immagine sono due sequenze di vettori, $T$ token da una
parte e $N$ tessere dall'altra, cioè oggetti dello stesso tipo. Il numero di
tessere, però, non si può scegliere liberamente, perché ogni tessera in più
richiede altro calcolo e altra memoria.

`````{tab} Elementare

La divisione in tessere è quella già vista con i Transformer: la foto diventa un
mosaico, e le tessere si mettono in fila come le parole di una frase. Questa
volta, però, contiamo quante sono. Prima di dividerla, la foto da dodici
milioni di puntini si rimpicciolisce, per esempio fino a $224 \times 224$, poco
più di cinquantamila puntini. Con tessere da $16 \times 16$ ne stanno
$224 : 16 = 14$ per riga e altrettante per colonna, quindi $14 \times 14 = 196$
in tutto: una «frase» di 196 pezzi.

Ogni tessera viene trasformata in una lista di numeri, e a ciascuna si attacca
un'etichetta con il suo posto nel mosaico; senza l'etichetta il modello non
saprebbe quale tessera confina con quale. Nessuno dice al modello che due
tessere vicine vanno insieme: lo impara guardando milioni di foto.

Il lavoro che il modello deve svolgere non cresce in proporzione al numero di
tessere. Per capire ogni tessera, infatti, il modello la confronta con tutte le
altre, e con 196 tessere i confronti sono $196 \times 196$, poco meno di
quarantamila. Se ora raddoppiamo il lato della foto, da 224 a 448 puntini, le
tessere diventano $28 \times 28 = 784$ ($448 : 16 = 28$ per riga), cioè quattro
volte tante. I confronti, che si ottengono moltiplicando il numero delle tessere
per sé stesso, diventano sedici volte tanti.

Il confronto fra le tessere, tuttavia, è soltanto una parte del lavoro. L'altra
parte consiste in ciò che il modello fa su ogni tessera presa da sola, e in
totale cresce quanto il numero delle tessere: quattro volte, e non sedici. Con
qualche centinaio di tessere questa seconda parte pesa molto più dei confronti,
e i confronti prendono il sopravvento solo quando le tessere diventano
migliaia, tanto più tardi quanto più il modello è grande. Lo stesso calcolo si
ripresenta in ogni sistema che vede e parla.

`````

`````{tab} Superiore

Il ViT divide l'immagine in patch quadrate di lato $p$ e ne ottiene
$N = \lfloor H/p \rfloor \cdot \lfloor W/p \rfloor$; con $H = W = 224$ e
$p = 16$ si ha $N = 196$. Ciascuna patch viene appiattita in un vettore di
$\mathbb{R}^{3p^2}$ e proiettata linearmente in $\mathbb{R}^{d}$, e al
risultato si somma un embedding di posizione. Si ottiene così una matrice
$\mathbf{X} \in \mathbb{R}^{N \times d}$ (più la riga del token di classe,
quando è presente), che ha la stessa forma di una sequenza di embedding di
token. Di conseguenza i blocchi Transformer successivi trattano tutte le righe
allo stesso modo, qualunque sia la modalità da cui provengono. Le distribuzioni
dei due tipi di righe restano però diverse, e per questo, quando si innesta un
encoder visivo su un modello di linguaggio, occorre un connettore.

Da questa costruzione discendono due conseguenze. La prima è che il ViT ha
meno bias induttivo di una CNN. La località e l'equivarianza alla traslazione
restano infatti soltanto nella suddivisione iniziale e negli strati
feed-forward, applicati patch per patch, mentre l'auto-attenzione è globale; la
struttura bidimensionale rientra solo quando gli embedding di posizione si
interpolano per una risoluzione diversa {cite}`dosovitskiy2021image`. Con pochi
dati un ViT è quindi meno efficace di una rete convoluzionale, e il suo
vantaggio compare con pre-addestramenti molto grandi (da 14 a 300 milioni di
immagini nel lavoro originale).

La seconda conseguenza riguarda il costo di calcolo. Quello dell'attenzione,
$O(N^2 d)$, dipende dal quadrato del numero di patch: raddoppiare il lato
dell'immagine quadruplica $N$ e moltiplica per sedici quel termine. Il resto del
blocco (proiezioni e feed-forward) costa $O(N d^2)$, lineare in $N$. Contando i
FLOP, circa $4N^2 d$ contro $24 N d^2$, il termine quadratico supera quello
lineare solo per $N > 6d$, cioè oltre $4608$ patch per un encoder di dimensione
$d = 768$. Ad esempio, con $196$ patch l'attenzione vale circa il $4\%$ del
blocco.

`````

Resta la seconda decisione, in quale punto l'immagine e il testo si incontrano,
ed è da questa scelta che sono nate le architetture dei modelli che vedono e
parlano.

## Tre modi di far incontrare due flussi

Ridotti entrambi a sequenze di vettori, l'immagine e il testo sono i due flussi
che attraversano il sistema. Alla domanda su dove farli incontrare si sono date
diverse risposte, e quelle che hanno resistito sono tre. Non sono tre epoche,
ciascuna destinata a soppiantare la precedente: le tre soluzioni convivono,
perché servono a scopi diversi.

La prima soluzione allinea due spazi senza fonderli. Si addestrano insieme due
encoder separati, uno per le immagini e uno per i testi, su coppie formate da
un'immagine e dalla sua didascalia. I due encoder imparano così a portare una
foto e la sua didascalia in due punti vicini di uno stesso spazio di
embedding, e a tenere lontane le coppie che non si corrispondono. È l'idea di
CLIP {cite}`radford2021learning`, addestrato su 400 milioni di coppie di
immagine e testo raccolte dal web. Il modello che ne risulta non scrive nemmeno
una riga, ma misura quanto un'immagine e un testo si somigliano.

Che cosa voglia dire «vicini» è meno ovvio di quanto sembri. La {doc}`sezione
sull'allineamento </VisioneLinguaggio/allineare-due-spazi>` mostra che una
foto è più vicina a un'altra foto che alla propria didascalia (è il cosiddetto
*modality gap*), e che quindi le somiglianze misurate fra modalità diverse non
sono confrontabili con quelle misurate dentro una stessa modalità.

La seconda soluzione innesta un occhio, cioè un encoder visivo, su un modello
di linguaggio già addestrato. Fra i due si inserisce un **connettore**, una
funzione appresa che porta le feature delle tessere nello spazio degli
embedding del modello di linguaggio; lì il modello le legge come se fossero
token. Di norma l'encoder e il modello di linguaggio restano congelati, e si
addestra il connettore; in LLaVA, in una seconda fase, si riaddestra anche il
modello di linguaggio.

La terza soluzione rinuncia a distinguere le due modalità: un solo Transformer
elabora tessere e parole fin dall'ingresso, con gli stessi pesi. Nella versione
più estrema anche l'immagine viene ridotta a simboli presi da un elenco finito,
che sono token come le parole, e il modello legge e scrive indifferentemente i
token dell'immagine e quelli del testo.

[Il punto in cui i due flussi si incontrano spiega quasi sempre che cosa un
sistema sa fare e dove trova i suoi limiti]{.pt-matita}.

`````{tab} Elementare

Due persone che non parlano la stessa lingua possono lavorare insieme in tre
modi diversi.

Nel primo modo i due non si parlano mai. Si sono però allenati insieme, con un
gioco. Uno dei due guardava le foto, l'altro leggeva le frasi, e ciascuno
segnava le sue su una mappa che avevano in comune; poi si correggevano a
vicenda, finché ogni foto cadeva vicino alla sua frase e le coppie sbagliate
cadevano lontane. Finito l'allenamento, ciascuno continua a segnare sulla mappa
le sue foto o le sue frasi, e i segni restano lì, a distanze che si misurano con
un righello. Questo basta per ritrovare le cose («quale di queste diecimila foto
mostra il gatto nero sul muro?»), ma non per fare conversazione.

Nel secondo modo c'è un interprete fra i due. Uno guarda la scena e la
descrive nella sua lingua; l'interprete traduce la descrizione e la sussurra
all'altro, che è l'unico a parlare e continua a farlo come ha sempre fatto,
tutt'al più dopo un breve ripasso per abituarsi alle domande sulle foto. La
fatica sta tutta nell'insegnare all'interprete a tradurre bene, ed è poca,
perché nessuno dei due deve ricominciare da capo.

Nel terzo modo i due imparano una lingua sola, la stessa per entrambi. Non c'è
più nulla da tradurre, e con le parole di quella lingua si compone di tutto:
una frase e, allo stesso modo, un disegno. Ciò che ciascuno sapeva prima, però,
serve a poco, e la scuola va rifatta, spesso da capo. La lingua nuova,
inoltre, ha un dizionario con un numero limitato di parole: ciò che si vede va
detto con la parola più vicina che il dizionario contiene, e la sfumatura che
sta fra due parole va perduta.

La mappa serve a cercare, l'interprete a conversare, la lingua sola a produrre
frasi e disegni. Nessuno dei tre modi ha prevalso sugli altri, e capita spesso
di trovare l'interprete e la lingua sola usati insieme.

`````

`````{tab} Superiore

Le tre soluzioni si distinguono per la profondità alla quale avviene la
fusione delle due modalità.

*Tardiva, nello spazio delle rappresentazioni.* Due encoder producono due
vettori nello stesso $\mathbb{R}^{d}$, e l'unica interazione fra le modalità è
un prodotto scalare calcolato alla fine. Gli embedding delle immagini si
possono quindi precalcolare, e una ricerca in un archivio richiede un solo
prodotto matrice-vettore. In cambio manca un'interazione fine fra le parti
dell'immagine e le parole, e manca un decoder: il modello misura somiglianze e
non genera testo.

*Intermedia, tramite connettore.* Un encoder visivo produce
$\mathbf{Z} \in \mathbb{R}^{N \times d}$, e le righe di questa matrice entrano
in un modello di linguaggio pre-addestrato in uno di due modi: come token posti
in testa alla sequenza (un *prefisso* visivo), oppure attraverso strati di
cross-attention inseriti fra i blocchi, con le query provenienti dal testo e le
chiavi e i valori provenienti dall'immagine. Si addestra il connettore,
lasciando spesso congelati i due modelli. È la variante più economica, e
quella che riusa meglio ciò che esiste già.

*Precoce, nello spazio dei token.* Un solo Transformer elabora patch e testo
fin dall'ingresso, in un'unica sequenza, con la stessa attenzione e gli stessi
pesi per tutti gli elementi. Prima del Transformer l'immagine passa al più da
un tokenizzatore che la comprime, e non da un encoder che ne costruisce la
rappresentazione. Se l'immagine viene quantizzata in simboli di un codebook, il
modello diventa simmetrico (emette token visivi così come emette parole), ma
perde l'informazione scartata dalla quantizzazione. L'immagine può anche
restare continua, come nella variante che genera per diffusione. In entrambi i
casi il pre-addestramento è molto più lungo di quello richiesto da un
connettore.

Si noti che il confine fra la fusione intermedia e quella precoce è meno netto
di quanto la tripartizione suggerisca, e i sistemi reali sono spesso ibridi.
Chi lavora sui modelli a token, inoltre, distingue soltanto due tipi di
fusione, e chiama tardiva anche quella intermedia, perché anch'essa, come la
prima, mantiene un encoder per ciascuna modalità. È questa la classificazione
adottata nella
{doc}`sezione sulla fusione </VisioneLinguaggio/fusione-precoce-tardiva>`.

`````

## I pezzi già costruiti

Dalla {doc}`rappresentazione del testo
</NaturalLanguageProcessing/rappresentare-testo>` serve l'embedding, la mappa
del significato in cui ogni parola è un vettore. In questa mappa la vicinanza
si misura con la similarità del coseno, un numero compreso fra $-1$ e $+1$. Ad
esempio *gatto* e *felino* hanno un coseno alto, mentre *gatto* e *mercoledì*
hanno un coseno vicino a $0$, perché non hanno niente in comune; il valore $-1$
indicherebbe direzioni opposte, e fra due parole non si osserva quasi mai. Il
lavoro che comincia ora è portare in questo stesso spazio anche le fotografie.

Dalla {doc}`sezione sull'architettura </Transformers/architettura>` serve la
cross-attention. In essa le query $\mathbf{Q}$ provengono da una sequenza, qui
il testo, mentre le chiavi $\mathbf{K}$ e i valori $\mathbf{V}$ provengono da
un'altra, qui l'immagine: in questo modo ogni posizione del testo raccoglie
informazione dalle tessere.

Dalla {doc}`sezione sul post-training </Transformers/post-training>` serve
l’instruction tuning, che insegna a un modello abituato a continuare testi a
eseguire una consegna; qui permetterà di trasformare un modello che descrive
immagini in un modello capace di rispondere a domande. Infine la
{doc}`sezione su classificazione e transfer learning
</VisioneArtificiale/classificazione-transfer>` mostra come riusare una rete
pre-addestrata, congelandone i pesi oppure riaddestrandoli di poco. Nei sistemi
che seguono, infatti, l'encoder visivo e il modello di linguaggio sono quasi
sempre due reti già addestrate, ciascuna per conto proprio.

## Un avvertimento, prima di cominciare

I modelli che vedono e parlano hanno un difetto specifico: possono produrre una
risposta fluente determinata dal testo che la precede e non dall'immagine, e
nominare così oggetti che nella fotografia non ci sono. Questo difetto prende
il nome di **allucinazione visiva**.

`````{tab} Elementare

Uno studente ha letto migliaia di didascalie di fotografie. Se gli mostri una
spiaggia, ti dice che ci sono il mare, la sabbia e qualche ombrellone. Ha
ragione quasi sempre, ma non perché abbia guardato la foto: ha ragione perché
nelle didascalie delle spiagge compaiono quasi sempre il mare, la sabbia e gli
ombrelloni. Così, il giorno in cui gli mostri una spiaggia senza ombrelloni,
lui li nomina lo stesso.

Questo errore non dipende dalla sfortuna di un modello particolare. Non è
l'unico possibile: a volte è la foto, nella forma in cui arriva al modello, a
non mostrare abbastanza. È però l'errore che l'addestramento stesso favorisce.
[Se le parole giuste si indovinano dal contesto, guardare diventa
facoltativo]{.pt-matita}, e chi è addestrato a indovinare bene impara a farne a
meno.

`````

`````{tab} Superiore

Un modello che genera testo condizionato a un'immagine minimizza
$\mathcal{L}(\theta) = -\sum_t \log p_\theta(y_t \mid y_{<t}, \mathbf{I})$,
dove $y_t$ è il token al passo $t$ e $\mathbf{I}$ l'immagine. Nulla in questa
funzione di costo obbliga il modello a *usare* $\mathbf{I}$. Se il priore
linguistico concentra già la massa di probabilità sulla parola corretta, il
gradiente che spinge a sfruttare l'informazione visiva è debole, e [il modello
impara la statistica delle didascalie invece della scena]{.pt-matita}. È il
primo dei meccanismi dell’allucinazione visiva, e deriva da ciò che l'obiettivo
premia, non da un incidente. La {doc}`sezione sull'allucinazione
</VisioneLinguaggio/vedere-quel-che-non-ce>` elenca gli altri due: un encoder
che non distingue ciò che servirebbe, e dati di istruzione scritti da chi non
ha visto l'immagine.

`````

## Allineare, innestare, fondere

In questo capitolo le sezioni rispondono a cinque domande: come allineare due
spazi, come collegarli, come fonderli, quanto dettaglio si può dare al modello
e come capire se il sistema ha guardato l'immagine.

- {doc}`Allineare due spazi </VisioneLinguaggio/allineare-due-spazi>`: due
  encoder separati imparano a portare una foto e la sua didascalia in punti
  vicini dello stesso spazio, con l'addestramento *contrastivo* di CLIP
  {cite}`radford2021learning`, che avvicina le coppie giuste e allontana quelle
  sbagliate. Ne deriva un classificatore le cui classi si scrivono a parole: è
  il trasferimento senza esempi (*zero-shot*), sul quale il lavoro originale
  concentra i suoi esperimenti.
- {doc}`Innestare gli occhi </VisioneLinguaggio/innestare-gli-occhi>`: il
  connettore fra un encoder visivo e un modello di linguaggio già addestrato,
  di norma congelato. Sono stati provati tre tipi di connettore, e nei modelli
  aperti si è diffuso il più semplice, per ragioni che contano più della sua
  forma.
- {doc}`Fusione precoce e tardiva
  </VisioneLinguaggio/fusione-precoce-tardiva>`: l'immagine ridotta fin
  dall'ingresso a simboli presi da un elenco, come le parole. Si discute che
  cosa si guadagna potendo anche produrre l'immagine, e che cosa si perde
  approssimandola con la voce più vicina dell'elenco.
- {doc}`Il costo del dettaglio </VisioneLinguaggio/risoluzione-e-dettaglio>`:
  quanti pixel dell'immagine riceve il modello, perché un'immagine grande
  occupa molto spazio nella sequenza, come la si divide in riquadri e che cosa
  serve per leggere un documento invece di riconoscere una scena.
- {doc}`Allucinazione visiva </VisioneLinguaggio/vedere-quel-che-non-ce>`: il
  modello che descrive una fotografia senza averla guardata, come si misura
  questo difetto, e i sistemi che dalla percezione passano all'azione.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- La pipa di Magritte riassume il problema: il disegno non è la cosa, la
  parola non è il disegno, e a tenere insieme le tre cose è la nostra mente.
  Insegnare questo passaggio a una macchina è il compito dei modelli che
  vedono e parlano.
- Le due materie hanno nature opposte. Una pagina scritta arriva già divisa in
  pezzi, le parole, che sono le stesse per tutti; una fotografia è un tappeto
  di puntini colorati senza cuciture, e il confine fra il gatto e il muro lo
  vediamo noi, ma nei numeri non c'è.
- Il primo passo, di solito, è lo stesso: rimpicciolire la foto,
  dividerla in tessere e metterle in fila come le parole di una frase,
  attaccando a ciascuna un'etichetta che dice dove stava. Da quel momento
  immagine e testo sono due sequenze di pezzi, e resta da decidere dove si
  incontrano. Il costo cresce più in fretta del numero di tessere. Se le
  tessere raddoppiano, i confronti fra tessere quadruplicano, mentre il lavoro
  che il modello svolge su ogni tessera, sommato su tutte, raddoppia soltanto.
  I confronti, però, prevalgono solo quando le tessere diventano migliaia.
- Questi modelli si distinguono per il punto in cui i due flussi si incontrano,
  e le soluzioni che hanno resistito sono tre: due persone che non si parlano
  ma, allenate insieme, segnano le cose sulla stessa mappa (serve a cercare);
  un interprete che traduce per chi sa già parlare (serve a conversare); una
  lingua sola insegnata a tutti e due (serve a produrre). Nessuna delle tre
  soppianta le altre.
- C'è un rischio da tenere presente fin da subito: un modello che vede e parla
  può parlare benissimo senza aver guardato, come lo studente che ha letto
  migliaia di didascalie di spiagge e ti nomina gli ombrelloni anche quando
  non ci sono. È un comportamento che l'addestramento stesso premia.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il problema non è di formato ma di raccordo fra le rappresentazioni: manca
  uno spazio in cui la vicinanza abbia lo stesso significato per una misura di
  luce e per una parola.
- Testo e immagine hanno nature opposte: il testo è discreto e già simbolico,
  mentre l'immagine è un reticolo continuo senza unità naturali, nel quale la
  distanza fra i pixel non misura la distanza fra i significati.
- Il ViT {cite}`dosovitskiy2021image` trasforma l'immagine in una sequenza
  dividendola in patch: con un'immagine di $224 \times 224$ pixel e patch di
  $16 \times 16$ si ottengono 196 token. Il costo dell'attenzione cresce con
  $N^2$, quello di proiezioni e feed-forward con $N$, e il termine quadratico
  domina solo per $N > 6d$.
- Dal punto in cui i due flussi si incontrano discendono tre famiglie:
  allineare due spazi senza fonderli (CLIP {cite}`radford2021learning`),
  innestare un connettore su un modello di linguaggio già addestrato, oppure
  elaborare patch e parole in un solo Transformer fin dall'ingresso, spesso
  con l'immagine ridotta a token di un unico vocabolario. Le tre famiglie non
  si superano a vicenda, perché servono a scopi diversi: la prima a cercare,
  la seconda a conversare, la terza a produrre.
- L'obiettivo di addestramento non obbliga il modello a usare l'immagine:
  quando il priore linguistico (la statistica delle didascalie, appresa prima e
  indipendentemente dall'immagine) basta a indovinare la didascalia, il
  modello può rispondere senza servirsene. È una delle cause
  dell'allucinazione visiva, e deriva dall'obiettivo stesso, non da un caso
  sfortunato.
```

`````
