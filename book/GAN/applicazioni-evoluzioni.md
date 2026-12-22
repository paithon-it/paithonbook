---
titolo_ricerca: "GAN: da DCGAN a StyleGAN, e le applicazioni"
descrizione: "Le tappe delle GAN: DCGAN, conditional GAN, BigGAN, StyleGAN,
  pix2pix e CycleGAN, VQ-GAN. Poi le applicazioni e il passaggio ai modelli di
  diffusione."
---
# Evoluzioni e applicazioni

Le prime immagini generate da una GAN, nel 2014, erano cifre scritte a mano di
$28\times28$ pixel, volti in bianco e nero di $48\times48$ e piccole immagini a
colori di $32\times32$: si riconosceva che cosa rappresentavano, ma nessuno le
avrebbe scambiate per fotografie. Cinque anni dopo un sito,
*thispersondoesnotexist.com*, produceva uno dopo l'altro volti fotorealistici di
persone che non esistono. Fra le due date si colloca una sequenza di idee, quasi
una all'anno, che hanno trasformato un'intuizione fragile in una delle famiglie
di modelli generativi più influenti del decennio. Le ripercorriamo seguendo il
filo delle idee più che l'ordine cronologico.

Ciascuna di queste idee lascia al loro posto le due reti, il generatore e il
discriminatore, e si può leggere come una modifica alle regole del loro duello.
Di volta in volta cambia il modo in cui le due reti analizzano le immagini,
oppure ciò che il generatore riceve oltre al rumore, il momento in cui riceve
le istruzioni, o ciò che deve conservare mentre produce l'immagine. In una
variante, VQ-GAN, cambia perfino lo scopo del duello.

## DCGAN: dare occhi alla rete

La prima GAN usava soprattutto strati completamente connessi
(*fully-connected*), cioè strati in cui ogni valore in uscita dipende da tutti
i valori in ingresso. Per uno strato di questo tipo un'immagine è un vettore
privo di struttura spaziale, e il fatto che due pixel siano vicini non entra
nel calcolo. Nelle immagini naturali, invece, i pixel vicini sono fortemente
correlati (in un tratto di cielo un pixel azzurro ha intorno altri pixel
azzurri), e le convoluzioni sono costruite apposta per sfruttare questa
struttura. Una variante convoluzionale compariva già nell'articolo del 2014, ma
il suo addestramento era instabile e mancava un insieme di scelte che lo
rendesse riproducibile. Queste scelte arrivano alla fine del 2015 con la
**DCGAN** (*Deep Convolutional GAN*) di Radford, Metz e Chintala
{cite}`radford2016unsupervised`.

`````{tab} Elementare
L'idea è dare alla rete lo strumento adatto per "vedere": una piccola griglia di
numeri che scorre sopra l'immagine, casella per casella, e reagisce a una certa
forma (un bordo verticale, una macchia chiara su fondo scuro, la trama di un
tessuto). Questa piccola griglia si chiama filtro, e l'operazione di farla
scorrere si chiama convoluzione; i numeri da mettere nei filtri sono ciò che la
rete impara. Il discriminatore analizza l'immagine in questo modo, con lo stesso
tipo di filtri di un qualsiasi classificatore. Il generatore compie il percorso
inverso: parte da un centinaio di numeri casuali e li fa crescere fino a
ottenere un'immagine intera.

Resta da capire come si passa da questi numeri a un'immagine di qualche migliaio
di pixel. Il primo passaggio dispone quel centinaio di numeri in una griglia
minuscola, di $4\times4$ caselle, ma spessa: ogni casella contiene una pila di
valori, non un valore solo. Da lì in poi ogni passaggio raddoppia il lato della
griglia, da $4\times4$ a $8\times8$, poi a $16\times16$, fino ai $64\times64$
pixel delle immagini della DCGAN, mentre la pila diventa sempre più sottile. I
pixel aggiunti a ogni passaggio non sono copiati da nessuna parte, ma *decisi*
dalla rete: dove prima c'era un pixel solo, il passaggio successivo ne mette
quattro, e i filtri stabiliscono quanto ciascuno debba essere chiaro o scuro.
Con questa architettura le immagini smettono di essere macchie e acquistano
bordi netti e coerenza.

Sui numeri di partenza si possono anche fare operazioni aritmetiche. Ad
esempio, si fa la media, posizione per posizione, dei numeri da cui sono nati
tre volti di uomini con gli occhiali, si sottrae quella di tre uomini senza
occhiali e si somma quella di tre donne senza occhiali: dal risultato il
generatore produce il volto di una donna con gli occhiali. [Con un solo
esemplare per gruppo l'operazione riesce solo a volte, perché gli «occhiali»
corrispondono a una zona di quei numeri, e non a un punto preciso]{.pt-matita}.
`````

`````{tab} Superiore
La DCGAN fissa una serie di scelte architetturali poi diventate standard. Per
l'upsampling il generatore $G$ usa convoluzioni trasposte (nell'articolo si
chiamano *fractional-strided convolutions*, e corrispondono a `ConvTranspose2d`
in PyTorch), mentre il discriminatore $D$ usa convoluzioni con *stride*;
nessuna delle due reti usa il pooling. Entrambe usano la *batch normalization*,
con due eccezioni che l'articolo stesso prescrive: niente batchnorm sullo
strato di uscita di $G$ e su quello d'ingresso di $D$, perché, applicata a
tutti gli strati, produceva oscillazioni dei campioni e instabilità. Le
attivazioni sono ReLU nel generatore, tranne l'uscita con $\tanh$, e LeakyReLU
nel discriminatore. Le scelte riguardano anche l'ottimizzazione: Adam con
learning rate $2\cdot10^{-4}$, perché il valore consigliato per Adam,
$10^{-3}$, si rivela troppo alto, e $\beta_1 = 0{,}5$ invece di $0{,}9$, un
valore con cui l'addestramento oscillava ed era instabile. Completano il quadro
i pesi inizializzati da $\mathcal{N}(0,\ 0{,}02^2)$, minibatch da $128$ esempi,
pendenza $0{,}2$ nelle LeakyReLU e l'assenza di strati nascosti completamente
connessi nelle architetture profonde.

L'articolo mostra anche che lo spazio latente $\mathcal{Z}$ ha una struttura
semantica. Un'operazione di aritmetica vettoriale come "uomo con occhiali $-$
uomo senza occhiali $+$ donna senza occhiali", decodificata da $G$, produce il
volto di una donna con gli occhiali. L'articolo stesso avverte, però, che sui
singoli vettori l'operazione è instabile, e che dà risultati stabili mediando i
$\mathbf{z}$ di tre esemplari per concetto. [La struttura esiste, ma è una
proprietà di regioni dello spazio, non di punti singoli]{.pt-matita}. Resta
comunque un primo indizio del fatto che la rete apprende una rappresentazione,
e non una tabella di esempi memorizzati.
`````

## Conditional GAN: prendere il controllo

Una GAN di base genera "qualcosa di plausibile", ma non le si può chiedere *che
cosa* generare. La **conditional GAN** {cite}`mirza2014conditional`, proposta
già alla fine del 2014, pochi mesi dopo l'articolo originale, aggiunge questo
controllo: oltre al rumore la rete riceve anche un'etichetta, e genera un
campione che la rispetta.

`````{tab} Elementare
Insieme ai numeri casuali diamo alla rete un'informazione in più: "voglio un 7",
oppure "voglio un gatto". Il primo esempio viene da MNIST, la raccolta di cifre
scritte a mano che da decenni si usa per provare i modelli: settantamila piccole
immagini di 28 pixel per lato, ciascuna accompagnata dalla cifra che
rappresenta.

La richiesta arriva alla rete come tutto il resto, cioè sotto forma di numeri.
Le richieste possibili si elencano una volta per tutte (le dieci cifre, oppure
le parole ammesse), e a ciascuna si assegna una casella: la richiesta diventa
così un piccolo gruppo di numeri, uno nella casella scelta e zero in tutte le
altre, aggiunto in coda al rumore. Sia il generatore sia il discriminatore
ricevono questa etichetta: il primo la usa come istruzione, il secondo per
giudicare non solo *se* l'immagine è verosimile, ma anche se corrisponde
all'etichetta richiesta. [In questo modo l'immagine non si ottiene più per
caso: la si chiede su misura]{.pt-matita}.
`````

`````{tab} Superiore
Si condiziona il gioco minimax a una variabile ausiliaria $y$: la classe, che
la rete riceve codificata come vettore (ad esempio one-hot), oppure
un'informazione di altro tipo. Il gioco diventa:

$$
\min_{G}\max_{D}\;\mathbb{E}_{(\mathbf{x},y)\sim p_{\text{dati}}(\mathbf{x},y)}\big[\log D(\mathbf{x},y)\big]
+\mathbb{E}_{y\sim p_y,\;\mathbf{z}\sim p_z}\big[\log\big(1-D(G(\mathbf{z},y),\,y)\big)\big].
$$

Qui $p_{\text{dati}}(\mathbf{x},y)$ è la distribuzione congiunta del dato e
della condizione, scritta con gli argomenti espliciti per distinguerla dalla
marginale sui soli dati, $p_{\text{dati}}(\mathbf{x})$; $p_y$ è la
distribuzione delle condizioni e $\mathbf{z}$ il rumore latente. Entrambe le
reti ricevono $y$ come ingresso aggiuntivo: $G(\mathbf{z},y)$ è il campione
generato coerente con $y$, e $D(\mathbf{x},y)$ è il giudizio del discriminatore
sulla coppia. L'articolo di Mirza e Osindero usa la barra, $D(\mathbf{x}\mid
y)$ e $G(\mathbf{z}\mid y)$; qui si usa la virgola, perché per la rete $y$ è un
ingresso in più. Il discriminatore resta però un classificatore condizionato:
se le condizioni dei campioni falsi si estraggono dalla stessa distribuzione di
quelle dei dati, $p_y = p_{\text{dati}}(y)$, il suo ottimo è

$$
D^*(\mathbf{x}, y) = \frac{p_{\text{dati}}(\mathbf{x}\mid y)}
{p_{\text{dati}}(\mathbf{x}\mid y) + p_G(\mathbf{x}\mid y)},
$$

cioè il discriminatore ottimo del gioco senza condizioni, classe per classe.

[Il condizionamento è l'idea da cui deriva quasi tutto ciò che
segue]{.pt-matita}. La traduzione immagine-a-immagine e, con altri modelli
generativi (diffusione, modelli autoregressivi), il *text-to-image* sono forme
di generazione condizionata a un ingresso sempre più ricco, che va da
un'etichetta discreta a un'intera frase.
`````

## SAGAN e BigGAN: guardare lontano, poi crescere

Condizionare una GAN alla classe non basta a farle disegnare bene mille classi
diverse. Nel 2018 due lavori, uno dopo l'altro, affrontano il problema nelle GAN
condizionate addestrate su ImageNet, la raccolta di oltre un milione di
fotografie divise in mille classi su cui si addestrano i classificatori di
immagini. La **SAGAN** (*Self-Attention GAN*) di Zhang, Goodfellow, Metaxas e
Odena inserisce l'attenzione nel generatore e nel discriminatore
{cite}`zhang2019self`. **BigGAN**, di Brock, Donahue e Simonyan, parte dalla
SAGAN, ne aumenta le dimensioni e introduce un modo di scegliere, al momento del
campionamento, quanto le immagini debbano essere belle e quanto varie: il
**truncation trick** {cite}`brock2019large`.

`````{tab} Elementare

La classe, qui, è l'etichetta della conditional GAN: «cane», «montagna»,
«tazza», una per ciascuna delle mille categorie di ImageNet. Le GAN precedenti
dipingevano come un pittore con il naso appoggiato alla tela: ogni strato della
rete guarda un piccolo pezzo dell'immagine e i pezzi accanto, e due zone lontane
comunicano soltanto passando di strato in strato. Il difetto si riconosceva nei
risultati. Cieli, mari e paesaggi, che sono fatti di trama, venivano bene; i
cani avevano un pelo perfetto ma zampe confuse, perché le quattro zampe devono
accordarsi fra loro e con il corpo, e stanno lontane l'una dall'altra.

[L'attenzione della SAGAN permette a ogni punto di guardare tutta la tela, e di
stabilire quanto gli servano i punti lontani]{.pt-matita}. Lo stesso meccanismo
serve anche all'esperto che giudica: gli permette di controllare che una zampa
in basso a sinistra sia coerente con quella in alto a destra. La rete impara a
usare l'attenzione per gradi: all'inizio il peso dell'attenzione vale zero, e la
rete dipinge come prima; poi lo aumenta quando le conviene. Guardare lontano
richiede però più calcoli, perché ogni punto guarda tutti gli altri: se i punti
raddoppiano, i confronti diventano quattro volte tanti.

BigGAN sceglie la soluzione che sembra meno ingegnosa e che invece rende di più:
ingrandire tutto. A ogni passo dell'addestramento esamina un gruppo di immagini
otto volte più numeroso di quelli dei modelli precedenti, e un gruppo così
grande contiene più tipi diversi di immagine: secondo gli autori, la correzione
che le due reti ne ricavano è per questo più affidabile. Le reti sono anche
più larghe, cioè hanno più filtri per strato e osservano più aspetti
dell'immagine in parallelo.

L'accorgimento più curioso riguarda i numeri casuali da cui parte ogni
immagine, una sequenza di più di cento numeri. Durante l'addestramento questi
numeri si estraggono come sempre: quasi tutti cadono vicino allo zero e
qualcuno lontano, ed è vicino allo zero che, numero per numero, la rete si è
esercitata di più. Al momento di generare, invece, BigGAN estrae di nuovo ogni
numero che si allontana dallo zero più di una soglia, finché non rientra: le
immagini che nascono da numeri vicini allo zero sono le più tipiche. Abbassando
la soglia ogni immagine diventa più bella, ma le immagini diventano anche più
simili fra loro, fino a mostrare sempre lo stesso cane della classe. La soglia
permette così di scegliere, dopo l'addestramento, il compromesso fra qualità e
varietà.

Questa regolazione ha però un punto debole, che riguarda la sequenza nel suo
insieme. Durante l'addestramento ogni numero, preso da solo, cadeva spesso
vicino allo zero, ma in ogni sequenza qualche numero cadeva lontano: la rete non
aveva mai visto una sequenza con tutti i numeri vicini allo zero. Davanti a
sequenze così alcune reti producono colori eccessivi e zone sature. BigGAN
rimedia con una regola aggiunta all'addestramento, che obbliga i filtri di ogni
strato a essere diversi fra loro e rende la rete più regolare: piccoli
cambiamenti nei numeri di partenza producono piccoli cambiamenti nell'immagine,
anche nelle zone che la rete ha visto poco. La regola non funziona sempre: fra
le reti che gli autori hanno addestrato con impostazioni diverse, senza la
regola la soglia funzionava in una rete su sei, con la regola in sei su dieci.

`````

`````{tab} Superiore

SAGAN nasce da un'osservazione sulle GAN convoluzionali condizionate addestrate
su ImageNet. Queste reti generano bene le classi che si distinguono per la trama
più che per la geometria (oceano, cielo, paesaggi), e male quelle con una
struttura geometrica ricorrente, come i cani, disegnati con il pelo realistico
ma senza zampe ben separate. Gli autori attribuiscono il fenomeno al campo
recettivo locale della convoluzione, con una spiegazione che i loro confronti
classe per classe sostengono: [una dipendenza fra regioni lontane si
forma solo attraverso una pila di strati, che l’ottimizzazione fatica a
coordinare]{.pt-matita}. Allargare i kernel, d'altra parte, farebbe perdere
l'efficienza computazionale e statistica della struttura locale.

Il blocco di SAGAN adatta a una GAN l'operazione *non-local*. Siano
$\mathbf{x} \in \mathbb{R}^{C \times N}$ le feature di uno strato, con $N$
posizioni e $C$ canali. Tre proiezioni $1\times1$,
$f(\mathbf{x}) = \mathbf{W}_f\mathbf{x}$,
$g(\mathbf{x}) = \mathbf{W}_g\mathbf{x}$ e
$h(\mathbf{x}) = \mathbf{W}_h\mathbf{x}$, svolgono il ruolo di chiave, query e
valore, e portano tutte a $\bar C = C/8$ canali; una quarta,
$\mathbf{W}_v \in \mathbb{R}^{C \times \bar C}$, riporta il risultato a $C$
canali. Qui la posizione che guarda è $j$ e quella guardata è $i$, al contrario
della convenzione $z_{ij} = \mathbf{q}_i^\top\mathbf{k}_j$ usata nella
{doc}`sezione sull'attenzione </Transformers/attenzione>`. Il blocco calcola:

$$
\beta_{j,i} = \frac{\exp(s_{ij})}{\sum_{i=1}^{N}\exp(s_{ij})},\quad
s_{ij} = f(\mathbf{x}_i)^\top g(\mathbf{x}_j),\qquad
\mathbf{o}_j = \mathbf{W}_v \sum_{i=1}^{N}\beta_{j,i}\,h(\mathbf{x}_i),
$$

e l'uscita del blocco è $\gamma\,\mathbf{o}_j + \mathbf{x}_j$, dove $\gamma$ è
uno scalare appreso e inizializzato a zero: la rete parte così da un
comportamento locale, e solo gradualmente dà peso alla dipendenza a lunga
distanza. Il blocco compare sia in $G$ sia in $D$, e richiede un tempo
quadratico in $N$. SAGAN applica anche la normalizzazione spettrale
{cite}`miyato2018spectral` al generatore oltre che al discriminatore, e usa
learning rate diversi per le due reti (la *two time-scale update rule* di
Heusel e colleghi {cite}`heusel2017gans`). Questa regola rende superflui i
turni sbilanciati, cioè più aggiornamenti del discriminatore per ogni
aggiornamento del generatore.

BigGAN parte dall'architettura di SAGAN e la ingrandisce in più direzioni. Il
*batch* è otto volte più grande (2048 esempi) e gli strati hanno il 50% di
canali in più. L'embedding della classe è condiviso fra gli strati, e una
proiezione lo trasforma nei guadagni e negli scostamenti della normalizzazione
condizionata di ciascuno. Con lo *skip-z*, infine, il vettore $\mathbf{z}$
viene diviso in parti da 20 componenti, una per risoluzione, ciascuna
consegnata a un diverso livello del generatore (in tutto $d_z = 120$ componenti
a $128\times128$, 140 a $256\times256$, 160 a $512\times512$). Sul vantaggio
del batch più grande gli autori avanzano una congettura: ogni batch copre più
mode della distribuzione, e per questo fornisce gradienti migliori a entrambe
le reti.

Il *truncation trick* interviene al campionamento. Il generatore, addestrato
con $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, riceve $\mathbf{z}$
da una normale troncata, in cui le componenti di modulo superiore a una soglia
$\tau$ vengono ricampionate. Abbassando $\tau$ i campioni si avvicinano alla
moda della distribuzione d'uscita. L'Inception Score, che nei modelli
condizionati non penalizza la mancanza di varietà, cresce in modo monotono,
mentre il FID prima migliora e poi peggiora; gli autori interpretano questo
andamento come un compromesso fra fedeltà e varietà, analogo a quello fra
precisione e richiamo. Osservazioni simili erano già state fatte
{cite}`marchesi2017megapixel`, ma la trattazione sistematica e il nome si
devono a BigGAN.

La troncatura sposta però la distribuzione d'ingresso rispetto a quella
dell'addestramento. I vettori troncati soddisfano
$\lVert\mathbf{z}\rVert_\infty \le \tau$, un evento che sotto
$\mathcal{N}(\mathbf{0}, \mathbf{I})$ ha probabilità
$\big(2\Phi(\tau)-1\big)^{d_z}$, esponenzialmente piccola nella dimensione
($\Phi$ è la funzione di ripartizione della normale standard). Davanti a questi
ingressi i generatori mal condizionati producono artefatti di saturazione. Il
rimedio è una regolarizzazione ortogonale rilassata,

$$
R(\mathbf{W}) = \lambda\,\lVert \mathbf{W}^\top\mathbf{W} \odot
(\mathbf{1} - \mathbf{I}) \rVert_F^2 ,
$$

con $\lambda = 10^{-4}$ (nell'articolo il coefficiente si chiama $\beta$,
lettera che qui indica già il peso dell'attenzione). Il termine penalizza la
somiglianza fra i filtri senza vincolarne la norma, e sulle configurazioni
provate porta la frazione di modelli che tollerano la troncatura dal 16% al
60%. StyleGAN applicherà la troncatura nello spazio $\mathcal{W}$, come
interpolazione verso lo stile medio, e lì la troncatura funziona in modo
affidabile senza modificare la funzione di perdita.

`````

## StyleGAN: il fotorealismo

StyleGAN è la famiglia di modelli che ha reso famose le GAN anche fra chi non le
ha mai studiate. Chi guarda i suoi volti sintetici senza una preparazione
specifica non sa distinguerli dalle fotografie meglio che tirando a sorte
{cite}`nightingale2022ai`. Il contributo di StyleGAN {cite}`karras2019style`,
però, riguarda l'architettura: un generatore basato sugli stili, che controlla
gli attributi dell'immagine scala per scala. Anche la qualità migliora (a parità
di addestramento e di iperparametri il FID su FFHQ scende da $5{,}25$ a $4{,}40$
rispetto al generatore tradizionale, un calo di circa un sesto), ma [il
risultato che distingue StyleGAN è il controllo]{.pt-matita}.

`````{tab} Elementare
StyleGAN non "disegna" il volto tutto in una volta, ma lo costruisce per
livelli, dal grossolano al fine. Gli strati iniziali decidono la posa e la forma
del viso, quelli intermedi i lineamenti, quelli finali i dettagli come le
lentiggini e le ciocche di capelli. A ogni livello il generatore consegna uno
**stile**, cioè una fila di cursori: un gruppo di numeri che, invece di entrare
tutto insieme all'inizio, arriva al singolo livello e stabilisce come quel
livello lavorerà.

I cursori non derivano direttamente dai numeri casuali di partenza. Fra gli uni
e gli altri c'è una piccola rete che li traduce, e serve a separare le
caratteristiche del volto: nei numeri di partenza posa, età e taglio dei
capelli sono intrecciati, e cambiando un solo numero cambiano tutti e tre
insieme.

La {doc}`sezione sul latente che si usa
</ModelliLatenti/il-latente-che-si-usa>` ha mostrato che senza aiuti questa
separazione non si ottiene. Qui l'aiuto c'è, ed è la struttura stessa del
generatore, perché ogni fila di numeri arriva a un livello diverso. La
separazione resta però parziale: il grossolano si separa bene dal fine, mentre
posa, età e capelli si separano meglio di prima, ma non del tutto.

Se si cambiano i cursori dei primi livelli cambia la posa; se si cambiano quelli
degli ultimi cambiano le lentiggini. Per questo si possono mescolare tratti di
volti diversi: con i cursori dei primi livelli presi da un volto e quelli degli
ultimi presi da un altro si ottiene un fotomontaggio impossibile, eppure
perfettamente coerente. Una piccola dose di casualità, poi, non passa dai
cursori: entra direttamente in ogni livello e decide i dettagli che nessuno
sceglie, come la posizione di una ciocca o la grana della pelle. Con gli stessi
cursori e una casualità diversa si ottiene la stessa persona, appena
spettinata.

StyleGAN non ha inventato la caratteristica che si nota per prima, cioè le
immagini grandi come una fotografia vera: le aveva ottenute l'anno prima il
modello da cui StyleGAN parte, la Progressive GAN, che faceva crescere le due
reti un pezzo alla volta. StyleGAN eredita quella risoluzione e vi aggiunge il
controllo.

Il fatto che il risultato sembri una fotografia, e non un disegno, non dipende
dai livelli: dipende dall'esperto, addestrato su fotografie vere, che boccia
tutto ciò che non lo sembra.
`````

`````{tab} Superiore
Una rete di *mapping* trasforma $\mathbf{z}$ in un vettore di uno spazio
latente intermedio $\mathcal{W}$, più disaccoppiato; i vettori di stile
$\mathbf{w}$ modulano ogni strato del generatore tramite l’*adaptive instance
normalization* (AdaIN); un rumore stocastico separato controlla i dettagli ad
alta frequenza. Ne risulta il controllo *scale-specific*. La rete di mapping è
un percettrone multistrato a 8 strati, con $\mathbf{z}$ e $\mathbf{w}$ a 512
componenti. Durante l'addestramento una parte delle immagini viene generata con
due vettori $\mathbf{w}$, passando dal primo al secondo a un livello scelto a
caso (*style mixing*): in questo modo gli strati non possono assumere che stili
contigui siano correlati.

In generazione si usa il *truncation trick* di BigGAN, trasferito in
$\mathcal{W}$:
$\mathbf{w}' = \bar{\mathbf{w}} + \psi\,(\mathbf{w} - \bar{\mathbf{w}})$, dove
$\bar{\mathbf{w}}$ è la media degli stili e $\psi < 1$. La trasformazione
avvicina i campioni alle regioni dense, e guadagna fedeltà a scapito della
varietà. Il FID registra questa perdita di varietà: nel confronto di
Kynkäänniemi e colleghi {cite}`kynkaanniemi2019improved` la configurazione di
StyleGAN più troncata, con volti belli e tutti simili, ha un FID di $91{,}7$,
contro il $4{,}5$ di quella ottimizzata per il FID.

La risoluzione $1024\times1024$ non è un contributo di StyleGAN: viene dalla
Progressive GAN dello stesso gruppo {cite}`karras2018progressive`, che l'anno
prima era riuscita ad arrivare fin lì facendo crescere le due reti un livello
alla volta. StyleGAN la dichiara come propria configurazione di base, «da cui
ereditiamo le reti e tutti gli iperparametri, salvo dove indicato». La
Progressive GAN aveva mostrato come *salire* la scala delle risoluzioni;
StyleGAN mostra come decidere che cosa succede a ciascun gradino. StyleGAN2
(2020) elimina poi i caratteristici artefatti "a goccia" ridisegnando la
normalizzazione: con questa revisione l'architettura raggiunge una forma
stabile, ed è in questa forma che la famiglia è entrata nell'uso corrente.
`````

## Sotto il cofano: crescere, modulare, e la goccia

Tre meccanismi di StyleGAN richiedono uno sguardo più da vicino: come si fanno
crescere due reti, che cosa significa consegnare uno stile a un livello, e da
dove veniva la macchia a goccia che StyleGAN2 ha eliminato. I primi due hanno
un interesse che va oltre StyleGAN. La crescita per gradini è l'esempio più
chiaro di un'idea che ritorna ogni volta che un addestramento è troppo pesante
per essere affrontato tutto insieme; gli stessi autori che l'avevano inventata,
però, l'avrebbero poi abbandonata. La modulazione degli strati è entrata nei
generatori di immagini di oggi, e si ritrova sotto un altro nome nella
{doc}`sezione sul Diffusion
Transformer </ModelliDiffusione/diffusion-transformer>`. La goccia, invece, è
un caso di studio su come si diagnostica un modello.

### Crescere per gradini

Un'immagine di $4 \times 4$ pixel ha sedici valori per canale, e a questa
risoluzione l'addestramento è molto più stabile, perché le mode da imparare sono
poche. A $1024 \times 1024$ i pixel sono oltre un milione, e l'addestramento
incontra due difficoltà. Per il discriminatore diventa molto più facile
distinguere i campioni generati da quelli veri, e questo amplifica
drasticamente i guasti del gradiente che arriva al generatore; la memoria,
poi, impone minibatch piccoli, che tolgono altra stabilità
{cite}`karras2018progressive`. L'idea della **Progressive GAN** è semplice da
enunciare: si comincia da $4 \times 4$, si aspetta che le due reti si
stabilizzino, poi si aggiunge uno strato a ciascuna e si raddoppia il lato
dell'immagine. Si passa così da sedici pixel a sessantaquattro, poi a
duecentocinquantasei, e via fino al milione.

Il momento delicato è il passaggio da un gradino al successivo. Se a due reti
che hanno appena trovato l'equilibrio si aggiunge di colpo uno strato nuovo,
con i pesi ancora casuali, l'equilibrio si rompe. La soluzione è una
**dissolvenza**: per un certo periodo l'immagine prodotta è una miscela fra
quella del gradino precedente (semplicemente ingrandita) e quella del gradino
nuovo, e nella miscela il peso dell'immagine nuova passa gradualmente da zero a
uno nel corso dell'addestramento. [All'inizio prevale l'immagine vecchia, alla
fine quella nuova, e in mezzo non c'è nessun salto]{.pt-matita}. Lo stesso
vale, in modo speculare, per il discriminatore.

`````{tab} Elementare

Un maestro che insegna a copiare un volto non fa cominciare dalle ciglia: fa
tracciare l'ovale, poi la posizione degli occhi, poi i lineamenti, e lascia i
dettagli per ultimi. Chi comincia dalle ciglia sbaglia tutto, perché non c'è
ancora una faccia su cui metterle.

La crescita per gradini procede allo stesso modo, con due allievi che si
controllano a vicenda. La dissolvenza consiste nel non cambiare foglio di colpo:
per un certo tempo il disegno consegnato è in parte quello vecchio ingrandito e
in parte quello nuovo, e la proporzione si sposta lentamente verso il nuovo. Chi
giudica non nota il passaggio, e continua a giudicare come prima.

L'articolo introduce altri tre accorgimenti, di quelli che non si trovano nei
manuali e fanno la differenza fra un addestramento che riesce e uno che
fallisce. Il primo fa in modo che tutti i pesi della rete reagiscano con la
stessa prontezza: altrimenti alcuni si adattano in fretta e altri restano
indietro, e lo stesso ritmo di apprendimento risulta troppo rapido per gli uni
e troppo lento per gli altri. Il secondo,
dentro il falsario, riporta i numeri a una grandezza standard dopo ogni
passaggio, perché in una gara a chi urla più forte tenderebbero a crescere senza
limite. Il terzo mostra all'esperto quanto sono diverse fra loro le immagini di
un gruppo, ed è il modo più diretto di smascherare un falsario che dipinge
sempre lo stesso quadro.

`````

`````{tab} Superiore

La dissolvenza agisce sugli strati $1\times1$ che convertono le mappe di
attivazione nei tre canali RGB (*toRGB*) e viceversa (*fromRGB*). Nel passaggio
dalla risoluzione $R$ alla risoluzione $2R$, per un certo numero di iterazioni
l'uscita è

$$
\tilde{\mathbf{x}} = (1 - \alpha)\, \mathrm{up}\big(\mathrm{toRGB}_R(\mathbf{h}_R)\big)
\;+\; \alpha\, \mathrm{toRGB}_{2R}(\mathbf{h}_{2R}),
\qquad \alpha: 0 \to 1,
$$

dove $\tilde{\mathbf{x}}$ è l'immagine prodotta dal generatore durante il
passaggio, $\mathbf{h}_R$ e $\mathbf{h}_{2R}$ sono le mappe di attivazione alle
due risoluzioni e $\mathrm{up}$ è un raddoppio per interpolazione. Il ramo
vecchio resta quindi in funzione e cede il passo con continuità. Il
discriminatore compie il percorso simmetrico sui *fromRGB*.

Gli altri tre contributi del lavoro sono questi:

- **Equalized learning rate.** I pesi si inizializzano da $\mathcal{N}(0,1)$ e
  si riscalano *a tempo di esecuzione* con la costante per-strato
  dell'inizializzatore di He, invece di applicarla all'inizializzazione. Il
  motivo è che gli ottimizzatori adattivi come Adam normalizzano
  l'aggiornamento peso per peso, per cui il tempo che un peso impiega ad
  adattarsi dipende dalla sua scala: con l'inizializzazione classica gli strati
  con pochi ingressi hanno pesi grandi, e si muovono più lentamente degli altri.
  Con la scalatura a tempo di esecuzione tutti i pesi hanno lo stesso
  intervallo dinamico e lo stesso passo effettivo.
- **Pixelwise feature normalization** nel generatore: dopo ogni convoluzione il
  vettore di attivazioni di ciascun pixel viene riscalato in modo che la media
  dei suoi quadrati sui canali valga uno. Non ha parametri appresi, e serve a
  impedire che le ampiezze divergano mentre la competizione fra le due reti si
  inasprisce.
- **Minibatch standard deviation**: al discriminatore si aggiunge un canale
  costante che contiene la deviazione standard delle attivazioni *attraverso il
  batch*. È una misura diretta della varietà del gruppo, e rende il *mode
  collapse* visibile a chi giudica.

`````

### Modulare invece di ordinare

Alla crescita per gradini StyleGAN aggiunge la **AdaIN**, *adaptive instance
normalization*. A ogni livello il segnale dentro il generatore è composto da
molti canali, e la AdaIN lavora su ciascun canale separatamente, in due tempi.
Prima lo normalizza, sottraendo la media e dividendo per la deviazione standard
calcolate su tutte le sue posizioni; poi gli applica una scala e uno
scostamento calcolati dallo stile di quel livello. Ogni canale esce quindi con
le statistiche dettate dallo stile, e [poiché lo stile cambia da livello a
livello, il controllo è per scala]{.pt-matita}: cambiando lo stile dei primi
livelli cambia la posa, cambiando quello degli ultimi cambiano le lentiggini.

Il meccanismo non nasce con StyleGAN. È l'AdaIN che Xun Huang e Serge Belongie
{cite}`huang2017arbitrary` avevano proposto per il trasferimento di stile, e che
la {doc}`sezione sul trasferimento di stile
</VisioneArtificiale/style-transfer>` ha già scritto in formula: consiste
nell'allineare la media e la deviazione standard dei canali del contenuto a
quelle dello stile. StyleGAN porta questa operazione dentro il generatore e la
applica livello per livello.

`````{tab} Elementare

Dentro il falsario, a ogni livello, il segnale viaggia su molte corsie
parallele, i canali, e ogni corsia ha un suo valore medio e una sua ampiezza di
oscillazione. La AdaIN lavora su queste corsie in due tempi. Nel primo tempo
tara ogni corsia: il valore medio e l'ampiezza delle oscillazioni vengono
riportati a zero e a uno, come in un mixer con tutti i cursori rimessi in
posizione neutra. Una corsia che valeva in media $5$ e oscillava di $2$ in su e
in giù esce con media $0$ e oscillazioni di $1$.

Nel secondo tempo si riassegna: a ciascuna corsia si danno di nuovo un valore
medio e un'ampiezza, e questa volta li stabilisce lo stile, cioè il gruppo di
numeri consegnato a quel livello. Se lo stile dice «media $3$, ampiezza $4$», la
corsia esce con quei valori, qualunque cosa valesse prima; della corsia di
partenza resta soltanto la forma, cioè dove sale e dove scende.

Lo stile non impartisce ordini all'immagine: regola il mixer, livello per
livello.

`````

`````{tab} Superiore

La AdaIN di StyleGAN {cite}`karras2019style` agisce separatamente su ciascuna
mappa di attivazioni $\mathbf{x}_i$, cioè sul canale $i$:

$$
\mathrm{AdaIN}(\mathbf{x}_i, \mathbf{y}) =
y_{s,i}\, \frac{\mathbf{x}_i - \mu(\mathbf{x}_i)}{\sigma(\mathbf{x}_i)}
+ y_{b,i},
$$

dove $\mu$ e $\sigma$ sono la media e la deviazione standard della mappa sulle
sue posizioni spaziali, e la coppia di vettori $(\mathbf{y}_s, \mathbf{y}_b)$ è
lo stile, ricavato da $\mathbf{w}$ con una trasformazione affine appresa per
ogni livello. Le loro componenti sul canale $i$ sono $y_{s,i}$ e $y_{b,i}$,
scritte in tondo perché sono numeri e non vettori. Dopo l'operazione la media e
la deviazione standard del canale valgono esattamente $y_{b,i}$ e
$\lvert y_{s,i}\rvert$, qualunque fosse il loro valore prima: lo stile decide
le statistiche di primo e secondo ordine, e della mappa sopravvive solo la
forma spaziale. In Huang e Belongie la coppia è
$\big(\sigma(\mathbf{s}_i), \mu(\mathbf{s}_i)\big)$, cioè le statistiche delle
feature di un'immagine di stile $\mathbf{s}$; StyleGAN la calcola invece da
$\mathbf{w}$, livello per livello, e da qui deriva il controllo per scala.

`````

### La goccia

Le immagini di StyleGAN avevano un difetto visibile a occhio nudo, e nella
maggior parte dei casi anche senza cercarlo: una macchia a forma di goccia
d'acqua, sempre uguale, in qualche punto dell'immagine. Quando nell'immagine
finita non si vedeva, la macchia era comunque presente nelle mappe intermedie
del generatore, e lì compariva praticamente sempre. Per un anno è rimasta un
fenomeno evidente e senza spiegazione. A renderla un enigma contribuiva anche il
comportamento del discriminatore, che esiste apposta per accorgersi di ciò che
non torna e invece la lasciava passare.

Karras e colleghi {cite}`karras2020analyzing` ne propongono una spiegazione,
sostenuta da un esperimento. Il primo tempo della AdaIN normalizza ogni canale
separatamente, e così elimina un'informazione che al generatore può servire:
quanto un canale è forte rispetto agli altri. Secondo l'ipotesi, il generatore
reintroduce questa informazione per una via nascosta. In un punto qualunque
dell'immagine produce un picco enorme, così alto da dominare la statistica del
canale; quando la normalizzazione divide per la deviazione standard gonfiata dal
picco, tutto il resto del canale esce ridotto della quantità che al generatore
serviva, come mostra il calcolo di {numref}`fig-picco-schiaccia`. Il picco è la
goccia, e per il generatore una macchia in un angolo è un danno minore della
perdita di quel controllo. A sostegno dell'ipotesi gli autori mostrano che,
togliendo dal generatore il passo di normalizzazione, le gocce spariscono del
tutto: è un indizio forte del movente, anche se non ne è la prova.

```{figure} ../figures/il-picco-che-schiaccia.svg
:name: fig-picco-schiaccia
:alt: "Due colonne a confronto. A sinistra, in alto, una corsia di sedici caselle disegnate come barrette sopra e sotto una mezzeria; in basso la stessa corsia dopo la taratura, che divide per quanto la corsia oscilla, e le barrette restano ben visibili. A destra la stessa corsia con una sola casella cambiata, un picco in terracotta molto più alto di tutte le altre barrette, con il suo valore, 8,0, scritto sopra perché la scala del disegno non arriva fin lì. Dopo la taratura, che ora divide per un numero molto più grande, tutte le altre barrette escono schiacciate, di poco più di tre volte, mentre il picco resta altissimo, col suo nuovo valore, 3,7, scritto sopra. In fondo il conto: l'ampiezza passa da 0,60 a 2,03 e il resto della corsia esce 3,4 volte più piccolo."
:width: 100%

Che cosa il picco permette di recuperare. A sinistra un canale qualunque (la
«corsia» del disegno), a destra lo stesso canale con una sola casella cambiata.
La normalizzazione divide per quanto il canale oscilla, e ora è il picco a
determinare questo divisore: tutto il resto esce più di tre volte più piccolo.
Quel fattore è l'ampiezza che la normalizzazione aveva tolto, e che il
generatore, secondo l'ipotesi di Karras e colleghi, recupera scegliendo quanto
alto fare il picco.
```

L'altra metà dell'enigma resta aperta, e gli stessi autori la lasciano senza
risposta: il discriminatore dovrebbe accorgersi di una macchia così costante, e
l'ipotesi non spiega perché non la penalizzi.

Il rimedio, introdotto con StyleGAN2, è elegante: [invece di normalizzare le
attivazioni, si normalizzano i pesi]{.pt-matita}. Lo stile scala i pesi della
convoluzione (la *modulazione*), e subito dopo i pesi vengono rinormalizzati (la
*demodulazione*) in modo che l'uscita torni, in media, ad ampiezza unitaria.
Sulla carta il risultato è quasi lo stesso, ma la demodulazione non guarda mai
il contenuto dell'immagine: lavora sui pesi, prima che l'immagine esista, e
quindi non lascia al generatore nessun varco attraverso cui far passare un
segnale. Con questa modifica le gocce spariscono.

```{admonition} Come si legge questa storia
:class: tip
Un difetto visibile in quasi ogni immagine è rimasto senza spiegazione per un
anno, e la spiegazione proposta indica, più che un errore nel codice, una
soluzione che l'ottimizzazione ha trovato a un vincolo dell'architettura. È la
differenza fra il debug di un programma, in cui qualcosa è scritto in modo
sbagliato, e la diagnosi di un modello, in cui un difetto sistematico può essere
la strada che l'obiettivo premia e che nessuno aveva previsto. Quando una rete
fa qualcosa di strano e ripetuto, la domanda più utile è che cosa la rete ci
guadagni, più che dove sia l'errore; il {doc}`capitolo sull'interpretabilità
</Interpretabilita/overview>` fa di questa domanda il proprio oggetto di studio.
```

Lo stesso lavoro che introduce questo rimedio contiene altre due revisioni
dell'architettura.

`````{tab} Elementare

La prima delle due revisioni mette da parte la crescita per gradini. La crescita
serviva a rendere stabile l'addestramento, ma nel frattempo si era imparato a
stabilizzarlo in altri modi, e per di più produceva un danno: fissava i
dettagli in posizioni precise del foglio. Il difetto si vedeva benissimo nei
volti in movimento, perché i denti restavano rivolti verso la macchina
fotografica invece di seguire la testa. Al posto dei gradini, dentro ciascuna
rete si aprono delle scorciatoie che portano il segnale oltre gli strati invece
di farlo passare attraverso tutti, e le due reti non usano lo stesso tipo di
scorciatoia.

La seconda revisione è una regola nuova che chiede al falsario di camminare a
passo costante: uno spostamento dei cursori di una certa ampiezza deve cambiare
l'immagine sempre della stessa misura, né di più né di meno, in qualunque punto
ci si trovi. La regola serve a eliminare i punti in cui uno spostamento minimo
stravolge l'immagine, e offre anche un vantaggio ulteriore: un falsario che
cammina a passo costante si lascia ripercorrere al contrario molto più
facilmente. Lo si può usare, cioè, per scoprire quali cursori produrrebbero una
fotografia che abbiamo già in mano, e quindi per stabilire se un volto l'ha
prodotto lui.

`````

`````{tab} Superiore

L'operazione eliminata è la AdaIN. Il varco che l'ipotesi della goccia le
attribuisce è la divisione per $\sigma(\mathbf{x}_i)$, il punto in cui il
calcolo si lascia dominare dai valori prodotti dal generatore stesso.

Al suo posto la modulazione moltiplica i pesi della convoluzione per la scala
dettata dallo stile, e la demodulazione li rinormalizza assumendo che gli
ingressi siano indipendenti e a varianza unitaria:

$$
w'_{ijk} = s_i \, w_{ijk},
\qquad
w''_{ijk} = \frac{w'_{ijk}}{\sqrt{\sum_{i',k'} \big(w'_{i'jk'}\big)^2 + \epsilon}},
$$

dove $i$ indicizza i canali d'ingresso, $j$ quelli d'uscita, $k$ le posizioni
spaziali del filtro, $s_i$ è la scala dettata dallo stile ed $\epsilon$ evita
la divisione per zero. Questi $w$ sono i pesi della convoluzione, e non hanno
niente a che vedere con il vettore $\mathbf{w}$ dello spazio latente
intermedio: sono due notazioni consolidate dello stesso articolo. Gli apici al
denominatore indicano gli indici della somma, che corre su tutti i canali
d'ingresso e su tutte le posizioni a canale d'uscita $j$ fissato, cioè calcola
il quadrato della norma dell'intero filtro che produce il canale $j$: $i'$ e
$k'$ variano, mentre l’$i$ e il $k$ del numeratore restano fissi.

La differenza sta nell'ipotesi statistica: la demodulazione non misura le
attivazioni vere, ma ne assume le statistiche, e per questo non offre nessun
canale in cui nascondere un segnale. Gli autori la dichiarano più debole
dell'instance normalization, perché si basa su ipotesi sul segnale invece che
sul contenuto effettivo delle mappe: il controllo sull'ampiezza vale in media,
e non su ogni singolo esempio. È proprio questo «in media» a chiudere il varco.

Lo stesso lavoro rivede la crescita progressiva, che serviva a garantire una
stabilità ormai ottenuta in altri modi e per di più dava ai dettagli una
preferenza per le posizioni fisse (i denti che restano allineati alla macchina
fotografica invece di seguire la posa). Al suo posto subentra una coppia
asimmetrica di architetture, e l'asimmetria è il risultato dello studio: fra le
nove combinazioni provate, il generatore funziona meglio con connessioni *skip*
e il discriminatore con connessioni residue, mentre un generatore residuo
peggiora i risultati in tutti i casi tranne uno, che riguarda un insieme di
immagini di automobili.

Il lavoro introduce poi la **path length regularization**. L'obiettivo ideale è
che un passo di ampiezza fissa in $\mathcal{W}$ produca nell'immagine un
cambiamento di ampiezza fissa, qualunque siano il punto di partenza e la
direzione. Lo scarto da questo ideale si misura sul gradiente di una proiezione
casuale dell'immagine rispetto a $\mathbf{w}$, e si penalizza la distanza della
sua norma da una costante:

$$
\mathbb{E}_{\mathbf{w},\, \mathbf{u} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})}
\Big( \big\lVert \mathbf{J}_{\mathbf{w}}^{\top} \mathbf{u} \big\rVert_2 - a \Big)^2,
\qquad
\mathbf{J}_{\mathbf{w}} = \frac{\partial g(\mathbf{w})}{\partial \mathbf{w}},
$$

dove $g$ è il generatore e $\mathbf{u}$ è l'immagine di rumore gaussiano su cui
si proietta (l'articolo la chiama $\mathbf{y}$, lettera che in StyleGAN indica
già lo stile); $a$ non è un iperparametro, ma una media mobile esponenziale
delle lunghezze osservate, cioè un bersaglio che si aggiorna durante
l'addestramento. Lo jacobiano non si calcola mai per esteso, perché basta
l'identità $\mathbf{J}_{\mathbf{w}}^{\top}\mathbf{u} =
\nabla_{\mathbf{w}}\big(g(\mathbf{w}) \cdot \mathbf{u}\big)$, che richiede una
normale retropropagazione.

Si tratta di un vincolo di buon condizionamento *numerico* della mappa dal
latente all'immagine. Il termine si intende nel senso dell'analisi numerica,
cioè come misura di quanto la mappa amplifica una differenza in ingresso, e non
va confuso con il condizionamento della GAN condizionale, che è un'etichetta
data in ingresso alle due reti. Il vincolo ha un effetto collaterale utile,
dichiarato dagli autori: i generatori così regolarizzati sono molto più facili
da invertire, cioè da usare al contrario per trovare il $\mathbf{w}$ che produce
una data fotografia, e questo permette di attribuire un'immagine generata alla
rete che l'ha prodotta.

`````

## pix2pix e CycleGAN: tradurre le immagini

Se si condiziona una GAN non a un'etichetta ma a un’*intera immagine*, si
ottiene un traduttore di immagini: da uno schizzo a una foto, da una mappa a
un'immagine satellitare, dal giorno alla notte. È il modello **pix2pix**
{cite}`isola2017image`, che ha però un limite: richiede coppie allineate, cioè
lo stesso soggetto ripreso nei due mondi che si vogliono tradurre l'uno
nell'altro (in termini tecnici, i due domini), e coppie di questo tipo sono
difficili da procurare. **CycleGAN** {cite}`zhu2017unpaired` elimina il limite
con la regola illustrata nella {numref}`fig-cyclegan`.

```{figure} ../figures/cyclegan-ciclo.svg
:name: fig-cyclegan
:alt: "Diagramma del ciclo di CycleGAN: una foto x viene tradotta dal generatore G in stile Monet, poi il generatore F la riporta indietro, ottenendo una ricostruzione che deve coincidere con la x di partenza."
:width: 90%

Il vincolo di andata e ritorno (in inglese *cycle-consistency*): tradurre e poi
ritradurre deve riportare al punto di partenza.
```

`````{tab} Elementare
CycleGAN impara a trasformare fotografie in quadri di Monet, e viceversa, senza
mai vedere una fotografia accanto al quadro corrispondente: le bastano due
raccolte separate, una di fotografie e una di quadri di Monet. L'idea su cui si
basa è il **vincolo di andata e ritorno**: se prendi una foto, la converti in
"stile Monet" e poi la riconverti in foto, devi ritrovare la foto di partenza.

Detta così, la regola sembra avere una scappatoia evidente: al traduttore
converrebbe non cambiare niente e restituire la foto così com'è, rispettando il
vincolo senza fatica. In realtà non gli conviene, perché il vincolo di andata e
ritorno non agisce da solo: c'è sempre anche un esperto, uno per dominio,
addestrato a distinguere i veri Monet dai falsi, e un traduttore che
restituisce la foto così com'è viene smascherato subito. Le due regole si
sostengono a vicenda: l'esperto obbliga a cambiare stile, il ciclo obbliga a
non stravolgere il contenuto.

Resta però una scappatoia più sottile, e i traduttori la trovano. Si può
dipingere un Monet credibile e nascondervi dentro la foto, sotto forma di una
trama di puntini troppo debole perché l'occhio la veda: al ritorno il traduttore
dell'altro verso rilegge la trama e ricostruisce la foto identica. L'esperto è
soddisfatto e il giro si chiude, ma nessuno garantisce che nel quadro ci siano
gli stessi alberi della foto. [Un'andata e ritorno perfetta non dimostra che il
soggetto abbia fatto il viaggio]{.pt-matita}.
`````

`````{tab} Superiore
Si addestrano due generatori, $G:\mathcal{X}\to\mathcal{Y}$ e
$F:\mathcal{Y}\to\mathcal{X}$, insieme a due discriminatori, e alle due perdite
avversarie si aggiunge la **cycle-consistency loss**:

$$
\mathcal{L}_{\text{cyc}}=\mathbb{E}_{\mathbf{x}}\big\lVert F(G(\mathbf{x}))-\mathbf{x}\big\rVert_1
+\mathbb{E}_{\mathbf{y}}\big\lVert G(F(\mathbf{y}))-\mathbf{y}\big\rVert_1 .
$$

I due termini misurano, in norma $\ell_1$, quanto la doppia traduzione si
discosta dall'originale: $G(\mathbf{x})$ porta $\mathbf{x}$ nel dominio
$\mathcal{Y}$, $F$ lo riporta indietro, e il risultato deve coincidere con
$\mathbf{x}$. Qui $\mathbf{y}$ è un'immagine del secondo dominio: è la lettera
usata da Zhu e colleghi, e non indica lo stile di StyleGAN. Nell'obiettivo
completo la $\mathcal{L}_{\text{cyc}}$ è pesata da un coefficiente $\lambda$
(nell'articolo, $\lambda = 10$): il rapporto fra le due spinte è un
iperparametro, e non fra i più innocui.

La cycle-consistency rende superfluo l'allineamento a coppie. Si potrebbe
pensare che il vincolo costringa anche a conservare il contenuto, ma questo è
vero solo in parte. Chu, Zhmoginov e Sandler {cite}`chu2017cyclegan` hanno
mostrato che CycleGAN impara a soddisfare
il ciclo nascondendo l'immagine di partenza dentro quella tradotta, sotto forma
di un segnale ad alta frequenza quasi invisibile a occhio, che $F$ rilegge poi
per ricostruire l'originale. Il ciclo si chiude, ma per steganografia, e non
perché il soggetto sia stato conservato: [una $\mathcal{L}_{\text{cyc}}$ bassa
non è di per sé una garanzia di fedeltà]{.pt-matita}.
`````

## Applicazioni

Le applicazioni delle GAN sono state moltissime, e tre di esse mostrano bene che
cosa una GAN sa fare e dove si ferma.

La prima è la **super-risoluzione**. SRGAN {cite}`ledig2017photo` ricostruisce
dettagli plausibili in immagini a bassa risoluzione, e la stessa idea si
ritrova nel restauro fotografico e nell’*upscaling*, cioè l'ingrandimento di
un'immagine senza che diventi sgranata. La parola «plausibili» va presa alla
lettera, perché indica il limite del metodo: [la rete non recupera i dettagli
che nella foto piccola non c'erano, ma li inventa in modo
verosimile]{.pt-matita}. Su una foto di famiglia questa è una scelta estetica;
su una lastra medica o su un fotogramma di sorveglianza è un'insidia, perché il
risultato ha l'aspetto di un'informazione e non lo è.

La seconda è la generazione di **dati sintetici**: volti, lastre mediche, scene
stradali con cui addestrare altri modelli quando i dati reali sono scarsi o
sensibili. Questo uso richiede due avvertenze. Un dato sintetico, anzitutto,
eredita le distorsioni del modello che l'ha generato (i *bias*: se il generatore
ha visto soltanto volti chiari, saprà produrre soltanto quelli). Inoltre un
dato sintetico non è per questo privato: un generatore può memorizzare
esempi di addestramento e riprodurli, e Carlini e colleghi ne hanno estratti da
GAN addestrate su CIFAR-10, anche se meno che dai modelli di diffusione di
qualità paragonabile {cite}`carlini2023extracting`. Una garanzia di
riservatezza richiede un addestramento apposito, con la {doc}`privacy
differenziale </AIResponsabile/privacy-e-robustezza>`, e l'utilità dei dati
sintetici per un compito si misura su quel compito.

La terza esce dal campo delle immagini. MolGAN {cite}`decao2018molgan` genera
direttamente il grafo di una molecola, cioè i suoi atomi e i legami fra di essi,
e affianca alla loss avversaria un obiettivo di apprendimento per rinforzo che
premia le proprietà chimiche desiderate. Sulla raccolta QM9 produce composti
validi quasi nel cento per cento dei casi, e soffre anch'essa di *mode
collapse*, come le GAN che generano immagini.

Nel campo dell'arte, nel 2018, il ritratto *Edmond de Belamy*, prodotto con una
GAN dal collettivo francese Obvious, fu battuto all'asta da Christie's per
432.500 dollari, a fronte di una stima iniziale di 7.000–10.000: la casa d'aste
lo presentava come il primo ritratto generato da un algoritmo mai arrivato
all'asta. In quell'occasione si aprì il dibattito sull'autorialità dell'arte
generativa, e proprio quel ritratto lo complicava: buona parte del codice era di
Robbie Barrat, un altro artista, che l'aveva pubblicato con una licenza aperta,
compreso il programma con cui Obvious aveva raccolto da WikiArt i quindicimila
ritratti usati per l'addestramento {cite}`vincent2018borrowed`; Obvious lo
riconobbe pubblicamente. La domanda "di chi è l'opera" aveva così due risposte
possibili ancora prima di chiedersi quale fosse il ruolo della macchina.

## VQ-GAN: il duello che fabbrica un alfabeto

Tutte le varianti descritte fin qui cambiano le regole del duello, ma ne
lasciano intatto lo scopo: alla fine si ottiene un'immagine, e a produrla è il
generatore. VQ-GAN, l'ultima variante, cambia invece lo scopo: il duello non
serve più a produrre immagini, ma a costruire un alfabeto con cui scriverle. A
scriverle è poi un modello già incontrato più volte, quello che predice il
simbolo successivo di una sequenza.

Un Transformer sa continuare qualunque sequenza di simboli presi da un elenco
finito, purché la sequenza non sia troppo lunga: in questo modo scrive testo, e
in questo modo, nella {doc}`sezione sulla
generazione di suono e musica </Audio/generazione-audio>`, ha scritto musica.
Un'immagine non soddisfa nessuna delle due condizioni. I suoi valori non vengono
da un elenco finito, perché i pixel sono numeri che variano con continuità; e la
sequenza non è corta, perché i pixel sono centinaia di migliaia. Servono quindi
due riduzioni, e gli strumenti per entrambe sono già noti: un autoencoder per
accorciare la sequenza, e un codebook per renderne finiti i valori, cioè il
catalogo di vettori-tipo dei codec audio, quello del VQ-VAE
{cite}`oord2017neural`.

Accorciare la sequenza, però, crea un problema. Nel Transformer il costo
dell'attenzione cresce con il quadrato della lunghezza della sequenza (se la
sequenza raddoppia, il costo quadruplica), quindi la sequenza va accorciata
molto. Ma una compressione così forte produce immagini sfocate se la rete è
addestrata a somigliare all'originale pixel per pixel, perché il modo più sicuro
per somigliare a tutto è fare la media di tutto.

È a questo punto che interviene il duello. Patrick Esser, Robin Rombach e Björn
Ommer {cite}`esser2021taming` modificano il compressore in due modi. Il primo
sostituisce il confronto pixel per pixel con un giudizio percettivo, che misura
la somiglianza come la valuterebbe un occhio umano (due fili d'erba diversi
nello stesso prato sono la stessa cosa, una scritta storta no). Il secondo
contrappone al compressore un discriminatore. A quel punto il compressore non
può più limitarsi alla media, perché il discriminatore riconosce una media, e a
parità di compressione le immagini tornano nitide: un'immagine di
$256 \times 256$ pixel si riduce a una sequenza di $256$ simboli, che un
Transformer gestisce senza fatica. Da quel momento [generare un'immagine è,
alla lettera, scrivere una frase di 256 parole]{.pt-matita}.

`````{tab} Elementare

Un quadro si può dettare al telefono, se chi ascolta ha il tuo stesso catalogo:
mille tessere di mosaico numerate. Copri il quadro con una griglia di sedici
caselle per lato, per ogni casella scegli la tessera del catalogo che le
somiglia di più, e detti i numeri delle tessere: sono duecentocinquantasei
numeri, e con questi chi sta dall'altra parte rimonta il quadro. Il catalogo è
l'alfabeto, e i numeri sono la frase.

Chi rimonta il quadro non ha bisogno che i numeri vengano da un quadro vero: se
qualcuno gli inventa una sequenza plausibile di numeri, lui la rimonta lo
stesso. Inventare sequenze plausibili di simboli è il compito della macchina che
completa le frasi, e così un'immagine nuova diventa una frase nuova.

Il catalogo, però, va costruito bene, ed è qui che torna il duello. Se le
tessere si scelgono soltanto con il criterio della somiglianza, il catalogo si
riempie di tessere sbiadite: nel dubbio la scelta più prudente è sempre il
grigio medio, che somiglia un po’ a tutto e non rappresenta niente. Se invece un
esperto boccia le ricostruzioni sfocate, le tessere restano nette. L'esperto fa
il lavoro di sempre, ma ora il risultato del duello è un alfabeto, e non
un'immagine.

C'è poi un limite: il catalogo fissa un tetto alla qualità, e nei passaggi
successivi nessuno può recuperare ciò che nessuna delle mille tessere sa
rappresentare, per quanto sia bravo chi scrive le frasi. Le tessere devono
anche restare grandi: se ciascuna coprisse un pezzetto minuscolo, i
duecentocinquantasei numeri basterebbero soltanto per un angolo del quadro, e
chi lo rimonta si ritroverebbe con due mezze facce che non si guardano. I
quadri grandi si dettano a finestra, un riquadro alla volta, e dettare a
finestra funziona finché il quadro è fatto di elementi che si somigliano
dappertutto, come un prato o una città; per una figura al centro bisogna dire
anche in quale punto del quadro si sta lavorando.

`````

`````{tab} Superiore

L'encoder $E$ produce $\hat{\mathbf{z}} = E(\mathbf{x}) \in \mathbb{R}^{h
\times w \times d}$, e ogni vettore spaziale viene quantizzato all'elemento più
vicino del codebook $\mathcal{C} = \{\mathbf{e}_1, \dots, \mathbf{e}_K\}$, con
la regola e lo *straight-through estimator* già visti per il VQ-VAE
{cite}`oord2017neural`. La differenza sta nella loss del primo stadio, che
subisce due modifiche. La ricostruzione $\ell_2$ sui pixel viene sostituita da
una **loss percettiva**, cioè una distanza calcolata non fra i pixel delle due
immagini, ma fra le rappresentazioni che una rete già addestrata ricava da
ciascuna. A questa si aggiunge una **loss avversaria** con un discriminatore
*patch-based*, quello di pix2pix {cite}`isola2017image`, che giudica riquadri
invece dell'immagine intera e valuta quindi la resa locale più che il contenuto
globale. I due termini che tengono agganciati codebook ed encoder (la perdita
sul codebook e la *commitment loss*) restano quelli del VQ-VAE.

L'effetto dichiarato riguarda il fattore di compressione ammissibile. Con
$f = 16$ e $K = 1024$ un'immagine $256 \times 256$ si riduce a $16 \times 16 =
256$ indici, contro i $5\,120 = 32^2 + 64^2$ della gerarchia a due livelli di
VQ-VAE-2 {cite}`razavi2019generating`, pubblicato un anno e mezzo prima, con una
fedeltà di ricostruzione dello stesso ordine (il modello di punta del lavoro, su
ImageNet, mantiene $f = 16$ e sale a $K = 16\,384$).

I due limiti del compromesso sul valore di $f$ vengono da due esperimenti
diversi dell'articolo. Il limite superiore: gli autori osservano che oltre un
certo numero di dimezzamenti la qualità della ricostruzione peggiora, e che la
soglia dipende dal dataset. Il limite inferiore: se si tiene fissa la lunghezza
della sequenza a $16 \times 16 = 256$ e si varia $f \in \{1, 2, 8, 16\}$, la
porzione d'immagine coperta da quei 256 simboli si restringe al diminuire di
$f$, e sotto $f = 16$ le strutture globali non sono più coerenti (a $f = 8$
escono facce per metà barbute, con punti di vista incoerenti da una zona
all'altra). Il limite inferiore, quindi, non dipende dall'allungamento della
sequenza: a sequenza costante, è il campo visivo che si restringe.

Il secondo stadio è un Transformer autoregressivo sugli indici, addestrato a
massimizzare $\sum_i \log p(s_i \mid s_{<i})$ sulla sequenza serializzata in
ordine di scansione. Per risoluzioni superiori a quella di addestramento il
campionamento avviene a finestra scorrevole, condizionando ogni blocco al
contesto che ricade nella finestra: in questo modo si ottengono immagini di
dimensione arbitraria con una lunghezza di contesto fissa. Gli autori dichiarano
anche la condizione sotto cui il metodo funziona: il contesto disponibile basta
finché le statistiche del dataset sono all'incirca invarianti per traslazione,
oppure finché un condizionamento spaziale garantisce la coerenza. Dove la
condizione non vale (sintesi non condizionata su dati allineati), si rimedia
condizionando alle coordinate.

La stessa combinazione di perdite (ricostruzione percettiva, perdita avversaria
sui riquadri, più un termine che regolarizza il latente) è quella con cui è
addestrato l'autoencoder di Stable Diffusion, e non per caso, dato che Esser,
Rombach e Ommer sono tutti e tre fra i suoi autori. Lì, però, il latente resta
continuo, perché il termine che lo regolarizza è una KL leggera invece di una
quantizzazione, e a comporre l'immagine non è un Transformer autoregressivo ma
la diffusione.

Anche l'idea di trattare un'immagine come una sequenza di simboli è già
comparsa: la {doc}`sezione sulla fusione precoce
</VisioneLinguaggio/fusione-precoce-tardiva>` l'ha usata per i generatori
multimodali. VQ-GAN mostra da dove arriva l'alfabeto, e con quali compromessi lo
si costruisce.

`````

## Il passaggio di testimone ai modelli di diffusione

Verso il 2021 il primato passa ai modelli di diffusione, e a sancire il sorpasso
è l'articolo *Diffusion Models Beat GANs on Image Synthesis*
{cite}`dhariwal2021diffusion`, che lo misura su due fronti: un FID migliore di
quello di BigGAN su ImageNet, e una copertura più ampia della distribuzione,
misurata dal richiamo (una guida forte del campionamento, che aumenta la
fedeltà, ne fa perdere una parte, ma il richiamo resta comunque superiore a
quello della GAN). La rapidità del passaggio, però, si spiega con i due difetti
delle GAN. Un modello
di diffusione si addestra minimizzando una loss di regressione, con un bersaglio
che non dipende da un'altra rete, e quindi senza un duello da tenere in
equilibrio; e copre le mode della distribuzione molto meglio di una GAN.

L'idea dei modelli di diffusione è opposta a quella avversaria: si aggiunge a
un'immagine rumore gaussiano in quantità crescente, si addestra una rete a
stimarlo, e si genera partendo da rumore puro e togliendolo un passo alla volta.
(La parola «rumore» è la stessa usata finora, ma qui indica un'altra cosa: non i
numeri casuali in ingresso al generatore, ma la grana sparsa sopra
un'immagine.) Su questa base nascono Stable Diffusion {cite}`rombach2022high` e
DALL·E 2 (OpenAI, 2022): a entrambi si descrive a parole la scena desiderata
("un gatto nero seduto su un muro al tramonto"), e il modello produce l'immagine
corrispondente. In questo modo la generazione di immagini su richiesta è
arrivata al grande pubblico.

Stable Diffusion, in più, toglie il rumore non dall'immagine a grandezza
naturale ma da un latente, cioè da una sua versione compressa che occupa molta
meno memoria: per questo può girare anche su un computer di casa. Il
{doc}`capitolo sui modelli di diffusione </ModelliDiffusione/overview>` ne
descrive il meccanismo.

Le GAN, tuttavia, non sono scomparse, e il primo motivo è la velocità. Una GAN
produce l'immagine in un colpo solo, con un unico passaggio attraverso il
generatore, mentre la diffusione parte dal rumore e lo ripulisce un po’ per
volta, ripetendo l'operazione centinaia di volte, o decine con le tecniche più
recenti. Il vantaggio era così grande che la ricerca sulla diffusione ha
impiegato anni a colmare il divario, imparando a ottenere lo stesso risultato
in pochi passi invece che in molti, e per riuscirci ha spesso rimesso in gioco
un discriminatore. La distillazione avversaria (ADD, 2023)
{cite}`sauer2024adversarial` addestra un modello a generare in un numero di
passi fra uno e quattro: alla guida di un modello di diffusione già addestrato
affianca una loss avversaria, con un discriminatore che giudica le feature di
una rete di visione congelata. È il metodo con cui Stability AI ha costruito
SDXL Turbo.

Nel frattempo la famiglia delle GAN ha continuato a crescere. StyleGAN3 (2021)
{cite}`karras2021alias` affronta l'ultimo difetto di StyleGAN2: nelle
animazioni ottenute muovendosi nello spazio latente i dettagli restano
attaccati alle coordinate dei pixel invece di seguire la superficie del volto.
La causa è che il generatore trova riferimenti di posizione assoluta che non
dovrebbe avere, soprattutto nell'aliasing dei suoi strati. Gli autori trattano
ogni segnale come continuo e lo filtrano come si fa nell'elaborazione dei
segnali: così il generatore diventa equivariante alle traslazioni e, in una
variante, anche alle rotazioni, con un FID simile a quello di StyleGAN2.

GigaGAN (2023) {cite}`kang2023scaling` porta l'architettura a un miliardo di
parametri e la estende alla generazione da testo a immagine. Genera
un'immagine di $512$ pixel di lato in $0{,}13$ secondi, contro i quasi tre
secondi di Stable Diffusion 1.5 a FID paragonabile, pur restando, per
ammissione degli stessi autori, inferiore ai modelli di produzione per realismo
e composizione.

Infine R3GAN (2024) {cite}`huang2024gan` riparte dal problema della
convergenza. Gli autori usano una loss relativistica, in cui il discriminatore
giudica a coppie quanto un dato vero sembri più vero di uno generato, insieme
alle penalità $R_1$ e $R_2$ sul gradiente del discriminatore, calcolate
rispettivamente sui dati reali e su quelli generati. Penalizzata in questo
modo, la loss ha garanzie di convergenza locale, come la GAN regolarizzata
della {doc}`sezione sull'addestramento avversario </GAN/come-funziona>`. Con
essa gli autori eliminano uno per uno gli accorgimenti accumulati da StyleGAN,
adottano un'architettura moderna, e superano StyleGAN2 su FFHQ, ImageNet e
CIFAR-10.

Un discriminatore, poi, è servito a costruire una parte di Stable Diffusion, e
questo riguarda anche chi userà soltanto la diffusione. All'ultimo passo della
generazione c'è il decoder che riporta il latente ai pixel, lo stesso che nella
{doc}`sezione sul latente che si usa </ModelliLatenti/il-latente-che-si-usa>`
ricostruisce le immagini dopo una compressione di quarantotto volte. Il decoder
è stato addestrato anche con una loss avversaria, con un discriminatore
*patch-based* come quello di VQ-GAN, che si scarta al termine
dell'addestramento: a questo discriminatore si deve la nitidezza delle
ricostruzioni. [Il duello, insomma, è passato dal centro della scena a un ruolo
di supporto]{.pt-matita}.

```{admonition} Nota etica: i deepfake
:class: warning
La stessa tecnologia che genera volti fotorealistici genera anche i deepfake,
cioè video e audio falsi ma credibili di persone reali. Le conseguenze sono
serie: disinformazione, frodi, abusi non consensuali. Chi lavora con questi
modelli ha quindi una responsabilità concreta: verificare le fonti, sostenere i
sistemi che marcano un contenuto generato con una filigrana invisibile (il
*watermarking*) e ne registrano la provenienza, e ricordare che "verosimile" non
significa "vero".
```

Ciascuna delle varianti incontrate modifica le regole del duello, e una,
VQ-GAN, ne cambia anche lo scopo.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- La DCGAN cambia il modo in cui le due reti guardano le immagini: invece di
  trattare l'immagine come una lista di numeri, le fa esaminare con filtri che
  scorrono sopra di essa. Con questa variante le GAN smettono di produrre
  macchie.
- La conditional GAN aggiunge il controllo: insieme al rumore si consegna
  un'etichetta ("voglio un 7"), e la ricevono entrambe le reti, perché anche
  l'esperto deve poter dire "sarà pure un bel disegno, ma non è un 7".
- La SAGAN permette a ogni punto dell'immagine di guardare i punti lontani, e
  le zampe tornano al loro posto. BigGAN la ingrandisce e, al momento di
  generare, estrae di nuovo i numeri di partenza troppo lontani dallo zero: ne
  escono immagini più belle e meno varie, ma non tutte le reti tollerano questa
  regolazione.
- StyleGAN costruisce il volto per livelli e consegna a ciascun livello i
  propri cursori: da qui viene il controllo separato di posa, lineamenti e
  lentiggini. La risoluzione da fotografia, invece, era già stata ottenuta dal
  modello precedente, la Progressive GAN.
- Due meccanismi interni sostengono il tutto. Il primo è la crescita per
  gradini, da sedici pixel a un milione, con il passaggio da un gradino
  all'altro in dissolvenza invece che di colpo. Il secondo è il modo in cui
  agisce lo stile, che non impartisce ordini: riporta tutte le corsie del
  segnale alla stessa taratura e poi le ritara, come un mixer.
- Secondo la spiegazione dei suoi autori, la macchia a goccia delle immagini
  di StyleGAN era un picco enorme che il falsario produceva per far passare,
  attraverso quella taratura, un'informazione che la taratura gli toglieva; e
  lo sostiene un indizio forte: se si toglie la taratura, le gocce spariscono.
  StyleGAN2 sostituisce la taratura con un controllo che non guarda
  l'immagine, e mette da parte anche la crescita per gradini, sostituendola
  con scorciatoie che portano il segnale oltre gli strati.
- pix2pix e CycleGAN traducono un'immagine in un'altra (uno schizzo in una
  foto, una foto in un Monet). CycleGAN ci riesce senza coppie di immagini
  corrispondenti, grazie alla regola dell'andata e ritorno, che però funziona
  solo insieme all'esperto: da sola si lascia aggirare. E nemmeno insieme
  all'esperto garantisce che il soggetto sia conservato, perché il falsario
  può nascondere la foto dentro il quadro, in una trama che l'occhio non vede,
  e ritrovarla al ritorno.
- VQ-GAN cambia lo scopo del duello: i due non si sfidano più per inventare
  immagini, ma per costruire un alfabeto. Un'immagine diventa una sequenza di
  256 simboli presi da un catalogo di mille, e generarne una nuova equivale a
  scrivere una frase nuova, con la stessa macchina che completa il testo. Senza
  l'esperto il catalogo si riempirebbe di tessere sbiadite, perché per
  «somigliare» la scelta più sicura è sempre il grigio medio.
- Dal 2021 il primato passa ai modelli di diffusione (Stable Diffusion,
  DALL·E 2). Le GAN restano in uso dove conta la velocità (un colpo solo contro
  decine o centinaia di passaggi), continuano a evolversi (StyleGAN3, GigaGAN,
  R3GAN), e l'idea avversaria serve a costruire gli strumenti di oggi, anche
  quando nel prodotto finito l'esperto non c'è più.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- La DCGAN porta la convoluzione nelle GAN e ne fissa le scelte di
  addestramento (convoluzioni con *stride* al posto del pooling, batchnorm
  salvo che nello strato d'uscita di $G$ e in quello d'ingresso di $D$,
  $\tanh$ in uscita, Adam con $\beta_1 = 0{,}5$); la conditional GAN aggiunge
  il controllo tramite una variabile ausiliaria $y$ fornita a entrambe le reti.
- SAGAN {cite}`zhang2019self` aggiunge a $G$ e $D$ l'auto-attenzione (blocco
  *non-local* con $\gamma$ inizializzato a zero), e applica la normalizzazione
  spettrale anche a $G$. BigGAN {cite}`brock2019large` la scala e introduce il
  *truncation trick* (normale troncata al campionamento), un compromesso fra
  fedeltà e varietà reso praticabile dalla regolarizzazione ortogonale.
- StyleGAN introduce lo spazio latente intermedio $\mathcal{W}$, la
  modulazione per strato tramite AdaIN {cite}`huang2017arbitrary` e il rumore
  per livello. Il suo contributo è il controllo *scale-specific*, mentre la
  risoluzione è ereditata dalla Progressive GAN {cite}`karras2018progressive`,
  che la raggiunge con la dissolvenza sui *toRGB*/*fromRGB*, l'equalized
  learning rate, la normalizzazione pixelwise e la minibatch standard
  deviation.
- StyleGAN2 {cite}`karras2020analyzing` attribuisce gli artefatti a goccia a un
  passaggio nascosto di segnale attraverso l'instance normalization, con
  un'ipotesi che l'esperimento sostiene (senza normalizzazione le gocce
  spariscono), e li elimina con la modulazione e la demodulazione dei pesi. La
  rinormalizzazione agisce sui filtri sotto ipotesi statistiche, mai sulle
  attivazioni vere, e quindi non offre un canale nascosto. Nello stesso lavoro
  la crescita progressiva viene abbandonata e sostituita da una coppia
  asimmetrica (*skip* nel generatore, connessioni residue nel discriminatore),
  e arriva la *path length regularization*, che spinge un passo di ampiezza
  fissa in $\mathcal{W}$ a produrre un cambiamento di ampiezza fissa
  nell'immagine: migliora il condizionamento *numerico* della mappa
  $\mathcal{W} \to$ immagine e rende il generatore molto più facile da
  invertire.
- pix2pix e CycleGAN eseguono la traduzione immagine-a-immagine, la seconda
  senza coppie, grazie alla *cycle-consistency* pesata da un $\lambda$. Il
  ciclo, però, si può chiudere per steganografia, e quindi non certifica la
  fedeltà al soggetto.
- VQ-GAN {cite}`esser2021taming` sposta l'obiettivo del duello sul
  codebook. Encoder e codebook sono quelli del VQ-VAE, ma nel primo stadio
  la loss percettiva sostituisce l’$\ell_2$ e si aggiunge un discriminatore
  *patch-based*, e questo alza il fattore di compressione ammissibile
  ($f=16$: $256\times256 \to 16\times16 = 256$ indici su $K = 1024$, contro i
  5.120 di VQ-VAE-2). Sopra opera un Transformer autoregressivo sugli indici,
  a finestra scorrevole oltre la risoluzione di addestramento, che funziona
  finché le statistiche del dataset sono all'incirca invarianti per
  traslazione o c'è un condizionamento spaziale. La stessa combinazione di
  perdite è stata poi riusata nell'autoencoder di Stable Diffusion, con un
  latente continuo invece che quantizzato.
- Dal 2021 i modelli di diffusione (Stable Diffusion, DALL·E 2) prendono il
  primato nella generazione di immagini, con un FID migliore e un richiamo più
  alto. Le GAN restano rilevanti per la velocità di campionamento, nella
  distillazione avversaria dei modelli di diffusione (ADD) e come componenti
  di sistemi ibridi, compresi i decodificatori dei modelli latenti. La
  famiglia prosegue con StyleGAN3 (equivarianza a traslazioni e rotazioni),
  GigaGAN (testo-immagine con un miliardo di parametri) e R3GAN (loss
  relativistica con $R_1$ e $R_2$, localmente convergente).
```

`````

Il duello esce ridimensionato ma non archiviato. La sua eredità non è tanto una
famiglia di architetture quanto un modo di addestrare, che sopravvive dentro
sistemi che non si chiamano più GAN. La domanda da cui le GAN sono partite resta
invece la stessa: come produrre dati nuovi e plausibili senza un
originale con cui confrontarli. I capitoli che seguono le danno risposte
diverse, e la prima è quella dei {doc}`modelli di diffusione
</ModelliDiffusione/overview>`.
