---
titolo_ricerca: "Architetture storiche: da LeNet a ResNet"
descrizione: "Le architetture che hanno segnato il deep learning, da LeNet-5 e
  AlexNet a VGG, Inception, ResNet e DenseNet, e che cosa ciascuna ha cambiato."
---
# Le architetture che hanno fatto la storia

Dal 2010 al 2017, ogni anno, i laboratori di visione artificiale di mezzo
mondo si sono misurati nella gara di ImageNet, quella che AlexNet vinse nel
2012. Il compito era classificare oltre un milione di fotografie in mille
categorie, dal cane pastore alla tazza da caffè. Lette una dopo l'altra, le
classifiche di quegli anni raccontano la storia delle architetture.

Per ogni fotografia un programma poteva proporre cinque etichette, e la
risposta valeva come giusta se fra le cinque c'era quella corretta. La regola
si spiega con due fatti: in una fotografia compare di solito più di un oggetto,
e fra mille categorie alcune sono molto vicine fra loro (il pastore tedesco e il
pastore belga, ad esempio, sono due voci distinte). Con una sola risposta
ammessa, il punteggio avrebbe misurato in parte anche la fortuna. La
percentuale di fotografie per cui nessuna delle cinque proposte è giusta si
chiama **errore top-5**.

Nel 2011 l'errore del sistema migliore era intorno al 26%: in ventisei
fotografie su cento nessuna delle cinque proposte era quella giusta. Nel 2015
lo stesso errore era sceso sotto il 4%, un risultato migliore del 5,1% ottenuto
da una persona che si era esercitata a svolgere lo stesso compito sulle stesse
fotografie[^annotatore]. In quattro anni, dunque, un problema considerato
difficilissimo era stato quasi risolto.

Questo calo non si deve solo a più dati e a computer più potenti. Vi hanno
contribuito anche alcune **architetture**, cioè modi diversi di impilare gli
strati di una rete, e ciascuna ha spostato più in là il limite di ciò che si
riusciva a ottenere. Seguendole nell'ordine in cui sono nate si vede come si
progetta una rete profonda.

## LeNet-5: dove tutto comincia

Molto prima di ImageNet, dalla fine degli anni '80, Yann LeCun e i suoi
colleghi dei Bell Labs progettavano reti capaci di leggere le cifre scritte a
mano, ad esempio sugli assegni bancari. Già nel 1989 una loro rete più semplice
leggeva i codici di avviamento postale scritti a mano sulle buste della posta
americana[^zip1989]. Fu uno dei primi casi in cui una rete di
questo tipo funzionò su un problema reale, e non su un esercizio di laboratorio.

**LeNet-5** {cite}`lecun1998gradient` è la rete che venne dopo: la quinta della
serie (LeNet-1 risaliva al 1989), la più matura, e quella che si studia ancora
oggi. Fu messa alla prova sulle cifre di MNIST, le stesse che la rete del
{doc}`capitolo su PyTorch </PyTorch/moduli>` imparava a riconoscere: la rete e
la raccolta di cifre furono presentate nello stesso articolo.

`````{tab} Elementare
Una piccola lente scorre sull'immagine di una cifra, un pezzetto alla volta, e
cerca tratti semplici: un bordo, una curva, un angolo. È lo stesso stampino che
scorreva sul foglio a quadretti, e [la rete usa la stessa lente in ogni punto
dell'immagine: per questo ne deve imparare una sola, invece di una diversa per
ogni posizione]{.pt-matita}.

Dopo ogni passata della lente la rete riassume ciò che ha trovato: divide il
risultato in quadretti e di ciascun quadretto conserva un numero solo. Così
resta l'informazione che il tratto c'era, mentre si perde la sua posizione
precisa, e una cifra scritta un po’ più in alto, o un po’ più storta, lascia la
stessa traccia. Una seconda lente combina poi questi tratti in forme più
grandi, finché la rete decide quale cifra da 0 a 9 sta guardando.

Così lavora LeNet-5, che ha imparato a leggere le cifre scritte a mano meglio
di quasi tutti i programmi con cui fu confrontata.
`````

`````{tab} Superiore
LeNet-5 alterna strati convoluzionali, che condividono i pesi su tutta
l'immagine, e strati di sottocampionamento, antenati del *pooling*; li seguono
strati *fully-connected* per la classificazione finale, e le attivazioni sono
$\tanh$. La rete ha $60\,000$ parametri, un numero minuscolo per gli standard
odierni, ed è addestrata con la *backpropagation* sul dataset di cifre
manoscritte MNIST. [Introduce già i tre principi delle CNN]{.pt-matita}: la
connettività locale, la condivisione dei pesi, da cui discende l'equivarianza
alla traslazione, e il sottocampionamento, che aggiunge una tolleranza
approssimata agli spostamenti e alle piccole deformazioni.

Esaminata nei dettagli, però, LeNet-5 differisce dalla CNN dei manuali di
oggi. Gli strati di sottocampionamento S2 e S4, ad esempio, sommano i quattro
valori di una finestra $2\times2$, moltiplicano la somma per un coefficiente
addestrabile, aggiungono un bias e applicano al risultato una sigmoide:
l'operazione non è quindi né il massimo né la media semplice. Lo strato C5 è
una convoluzione $5\times5$ applicata a mappe $5\times5$, cioè uno strato denso
scritto in forma di convoluzione.

L'attivazione è $f(a) = A\tanh(Sa)$, dove $A = 1{,}7159$ è l'ampiezza e
$S = 2/3$ regola la pendenza nell'origine: con questi valori $f(1) = 1$ e
$f(-1) = -1$. In uscita, al posto della softmax, ci sono dieci unità a base
radiale, una per cifra, ciascuna con un prototipo scelto a mano e mantenuto
fisso: ogni unità misura la distanza del proprio ingresso dal prototipo, e la
cifra predetta è quella la cui unità misura la distanza minima. I parametri
addestrabili sono, strato per strato, $156$, $12$, $1\,516$, $32$, $48\,120$ e
$10\,164$, e la loro somma è $60\,000$.

Infine, lo strato convoluzionale C3 non collega ogni mappa in uscita a tutte le
mappe in ingresso, ma segue una tabella di connessione sparsa, fissata a mano.
LeCun motiva la scelta con due ragioni: mantenere il numero di connessioni entro
limiti ragionevoli e rompere la simmetria, in modo che mappe diverse imparino
caratteristiche diverse.
`````

## AlexNet: quando il deep learning vinse ImageNet

Per oltre un decennio le reti convoluzionali rimasero una tecnica di nicchia.
Leggevano cifre e caratteri, anche in sistemi messi in servizio (quello per gli
assegni bancari ne leggeva milioni al giorno), ma per la visione artificiale in
generale si usavano altri metodi. La svolta arriva nel 2012, quando AlexNet
{cite}`krizhevsky2012imagenet` vince la sfida ImageNet con un distacco di quasi
undici punti: un errore top-5 del 15,3%, contro il 26,2% del secondo
classificato, che usava ancora metodi costruiti a mano.

Il 15,3%, tuttavia, è il risultato che il gruppo ha presentato alla gara, e
non viene da una rete sola, ma da sette reti che lavorano insieme. Per ogni
fotografia ciascuna rete assegna un punteggio a ognuna delle mille categorie;
dei sette punteggi di ogni categoria si fa la media, e la risposta è formata
dalle cinque categorie con la media più alta. Due delle sette reti, inoltre,
erano state addestrate in via preliminare su un archivio di immagini più di
dodici volte maggiore: quindici milioni di immagini, contro 1,2 milioni.

La singola rete descritta nell'articolo ha un errore del 18,2% sull'insieme di
validazione. [Anche così il miglioramento fu tale da convincere il resto della
comunità che il deep learning funzionava]{.pt-matita}. La stessa distinzione
fra la singola rete e la combinazione di più reti tornerà con ResNet.

```{figure} ../figures/alexnet-2012.svg
:name: fig-alexnet
:alt: "A sinistra, gli otto strati addestrabili di AlexNet divisi in due colonne, una per ciascuna delle due GPU: cinque convolutivi in teal e tre densi in ocra. Fra il primo e il secondo strato, e fra il terzo, il quarto e il quinto, le due colonne restano separate; dopo il secondo strato, poi all'ingresso del primo strato denso e su ogni passaggio successivo, le connessioni incrociano da una GPU all'altra, disegnate come linee a X in terracotta. A destra, il confronto dell'errore top-5 delle sottomissioni a ImageNet: 26,2% per i metodi costruiti a mano, 15,3% per AlexNet."
:width: 96%

Una rete profonda addestrata su due GPU. A destra il calo dell'errore, che fece
notizia; a sinistra la rete divisa in due metà, una per scheda, che comunicano
soltanto agli incroci in terracotta.
```

La storia delle due schede grafiche da videogioco su cui fu addestrata AlexNet
apre la {doc}`sezione sulle prestazioni di PyTorch </PyTorch/prestazioni>`.
Per l'architettura conta invece il vincolo che quelle schede imposero. La
memoria di una sola scheda (3 GB) non bastava a contenere la rete, e gli autori
la divisero quindi in due metà, una per scheda, che si scambiano informazione
soltanto agli incroci segnati in terracotta nella {numref}`fig-alexnet`: dopo
il secondo strato convoluzionale, all'ingresso del primo strato denso e poi a
ogni passaggio fino all'uscita.

Non era la prima volta che il costo del calcolo influiva sulla forma di una
rete. In LeNet-5, quattordici anni prima, LeCun non collegava ogni mappa di uno
strato a tutte quelle dello strato precedente, anche per contenere il numero di
collegamenti. In AlexNet, però, il vincolo determina la forma dell'intera rete,
e non soltanto i collegamenti di uno strato.

`````{tab} Elementare
AlexNet è, in fondo, una LeNet più grande: ha molti più strati e molte più
"lenti", e viene addestrata su schede grafiche (le GPU, nate per far girare i
videogiochi) invece che sui normali processori.

Cambia anche il modo in cui ogni neurone decide quanto accendersi. La regola di
prima schiacciava i valori grandi verso un tetto, e vicino al tetto i valori
diventavano quasi tutti uguali: cinque e cinquanta uscivano quasi
identici, appena sotto il tetto. La rete non capiva più in quale verso
correggersi, e imparava molto lentamente. La regola nuova è più semplice: sotto
lo zero spegne il neurone, sopra lo zero lascia passare il numero così com'è.
Senza un tetto i valori grandi non vengono più schiacciati l'uno sull'altro, e
l'addestramento diventa molto più rapido. È la ReLU, il primo dei tre
accorgimenti descritti nella
{doc}`panoramica del capitolo </DeepLearning/overview>`.

Gli altri due accorgimenti combattono il difetto peggiore: la tendenza a
"imparare a memoria" le fotografie dell'addestramento. Il primo spegne a caso
una parte dei neuroni a ogni passata (il *dropout*): in questo modo nessun
neurone può contare sempre sugli stessi compagni per dare la sua risposta. Il
secondo non mostra mai la stessa fotografia due volte nello stesso modo, ma
ogni volta la ritaglia in un punto diverso, la specchia o ne sposta un po’ i
colori (la *data augmentation*).

Più grande e con questi accorgimenti, AlexNet ha imparato a distinguere mille
categorie di oggetti in fotografie reali, sfocate e disordinate come quelle che
tutti scattiamo ogni giorno.
`````

`````{tab} Superiore
AlexNet ha otto strati con pesi, cinque convoluzionali e tre *fully-connected*,
circa $60$ milioni di parametri, ed è addestrata su due GPU. Il numero esatto
dipende dalla versione che si considera, poiché ne circolano tre. La rete
dell'articolo ha $60\,965\,224$ parametri: tre delle sue convoluzioni ricevono
metà dei canali, perché l'altra metà risiede sull'altra scheda. La stessa
architettura senza quella divisione, in cui ogni filtro riceve tutti i canali,
ne ha $62\,378\,344$.

Infine, `torchvision.models.alexnet()` dichiara $61\,100\,840$ parametri,
perché non implementa nessuna delle due versioni, ma la variante più snella che
Krizhevsky ridisegnò nel 2014 in un secondo articolo, dedicato alla
parallelizzazione: i primi due strati passano da 96 e 256 filtri a 64 e 192, il
quarto da 384 a 256. È la versione che quasi tutti usano, convinti che sia
quella dell'articolo del 2012.

Le scelte decisive sono tre. La prima è l'uso delle attivazioni ReLU al posto di
$\tanh$, con cui i gradienti non saturano e l'addestramento è molto più rapido.
La seconda è il dropout negli strati densi, per contenere l'overfitting; la
terza è una data augmentation aggressiva, fatta di ritagli, riflessioni e
perturbazioni di colore. Nessuno di questi concetti è nuovo in assoluto, ma
AlexNet li combina alla scala giusta e sul dataset giusto.
`````

## Network in Network: una piccola rete dentro il filtro

Nel 2013, mentre la comunità assimilava la lezione di AlexNet, tre ricercatori
della National University of Singapore (Min Lin, Qiang Chen e Shuicheng Yan)
pubblicano un articolo dal titolo ricorsivo, **Network in Network** (NiN)
{cite}`lin2013network`, una rete dentro la rete. NiN non compare nella
classifica, perché non partecipa a ImageNet, ma contiene due idee che quasi
tutte le reti successive adotteranno.

`````{tab} Elementare
Ogni lente che scorre sull'immagine lascia dietro di sé un foglio di numeri, uno
per ogni punto, che dicono quanto quel punto somigliava al motivo cercato. Sono
le feature map presentate nella sezione
{doc}`Reti convoluzionali <reti-convoluzionali>`, e la rete ne accumula molte,
strato dopo strato. Se guardi un singolo punto
dell'immagine, la pila di mappe raccoglie molte opinioni su quel punto: una
dice che lì c'è un bordo, un'altra una macchia di colore, un'altra ancora una
trama.

La prima idea di NiN è una lente piccolissima, che guarda un solo punto alla
volta ma legge *tutte* le opinioni raccolte in quel punto e le combina in un
giudizio nuovo, come una piccola riunione di esperti convocata pixel per pixel.

La seconda idea riguarda la parte finale della rete. Le reti dell'epoca
collegavano tutto a enormi strati densi che decidevano la categoria, e lì
concentravano quasi tutti i loro collegamenti. NiN invece prepara una mappa per
ogni categoria: ogni mappa è assegnata in partenza alla sua categoria, e
l'addestramento le insegna a rispondere forte quando nell'immagine compare
quella categoria. Poi la rete calcola la media di ogni mappa, cioè quanto forte
la mappa ha risposto sull'intera immagine, e sceglie la categoria con la media
più alta. In questo modo
[una media prende il posto di milioni di collegamenti]{.pt-matita}.
`````

`````{tab} Superiore
Una **convoluzione $1\times 1$** con $C_{\text{in}}$ canali in ingresso e
$C_{\text{out}}$ in uscita applica al vettore dei canali di ogni pixel la stessa
trasformazione lineare, seguita dalla non-linearità. In altri termini, lascia
intatta la struttura spaziale e ricombina i canali, con soli
$C_{\text{in}} \cdot C_{\text{out}}$ pesi. Farne seguire una o due a una
convoluzione ordinaria equivale a far scorrere sull'immagine un piccolo
percettrone multistrato al posto di un filtro lineare, e da qui viene il nome
*network in network*.

All'altra estremità della rete, il **global average pooling** elimina gli
strati *fully-connected* finali. L'ultimo strato convoluzionale produce una
mappa di attivazione per classe; ogni mappa è ridotta alla propria media
spaziale, e il vettore che ne risulta passa direttamente alla softmax. [Il
pooling globale non ha parametri, mentre gli strati densi che sostituisce
contengono, in AlexNet, il 94% dei parametri della rete]{.pt-matita}, e con
meno parametri l'overfitting si riduce.

La percentuale si verifica a mano. Le tre matrici dense hanno dimensioni
$9216\times4096$, $4096\times4096$ e $4096\times1000$, cioè $58\,621\,952$
pesi, che con i rispettivi bias diventano $58\,631\,144$ parametri: il 94% dei
$62\,378\,344$ della versione non divisa, e il 96% dei $60\,965\,224$ di quella
dell'articolo. Ai cinque strati convoluzionali, che elaborano l'immagine,
resta soltanto la piccola frazione rimanente.
`````

Entrambe le idee ritornano in GoogLeNet, la rete che vince ImageNet l'anno
successivo.

## VGG: la profondità con filtri piccoli

Il Visual Geometry Group di Oxford (Simonyan e Zisserman
{cite}`simonyan2015very`) si pone nel 2014 una domanda semplice: che cosa
succede se si usano solo filtri piccolissimi, $3\times 3$, ma se ne impilano
molti? Ne nasce **VGG**, una rete elegante nella sua regolarità, che prende il
nome dalle iniziali del gruppo. Alla gara di quell'anno arriva seconda con un
errore top-5 del 7,3%, anche in questo caso ottenuto con una combinazione di
sette reti.

`````{tab} Elementare
Invece di una lente grande che guarda una zona ampia in una volta sola, come
quella da undici pixel per undici con cui cominciava AlexNet, VGG usa molte
lenti piccole, una dopo l'altra.

[Due lenti piccole in successione "vedono" quanto una lente più
grande]{.pt-matita}, e lo mostra un conto a mente su una sola riga di pixel. La
prima lente guarda tre pixel insieme e si sposta di un pixel alla volta. La
seconda guarda tre risultati della prima, e ciascuno di quei tre riassume tre
pixel: il primo i pixel da 1 a 3, il secondo quelli da 2 a 4, il terzo quelli
da 3 a 5. Nel complesso, quindi, la seconda lente vede i pixel da 1 a 5, cioè
quanto una lente da cinque. Allo stesso modo tre lenti in successione arrivano
a sette.

Questa scelta ha due vantaggi. Il primo è che fra una lente e l'altra passa la
ReLU, che piega i numeri spegnendo quelli sotto lo zero: con più lenti ci sono
più passaggi di questo tipo, in cui può succedere qualcosa di interessante. Il
secondo è che i numeri da imparare sono meno, perché due quadratini da tre per
tre hanno diciotto caselle, mentre uno da cinque per cinque ne ha venticinque.
È il principio dei mattoncini Lego: pochi pezzi uguali, combinati in molti
strati.

Il risparmio, però, riguarda le lenti, e la maggior parte dei numeri
di VGG sta altrove. In fondo alla rete restano gli enormi strati densi che
decidono la categoria, quelli che NiN aveva appena mostrato come eliminare. Lì
dentro stanno quasi nove decimi dei centotrentotto milioni di numeri che VGG
deve imparare, un totale che è più del doppio dei circa sessanta milioni di
AlexNet.
`````

`````{tab} Superiore
[Due convoluzioni $3\times 3$ in serie hanno lo stesso *campo recettivo* di una
$5\times 5$]{.pt-matita}, e tre in serie quello di una $7\times 7$, ma con più
non-linearità intermedie e meno parametri. Con $C$ canali in ingresso e in
uscita, ad esempio, un filtro $5\times 5$ richiede $25C^2$ pesi, mentre due
filtri $3\times 3$ ne richiedono solo $2\cdot 9C^2 = 18C^2$. VGG-16 e
VGG-19 portano la profondità a 16–19 strati, e diventano il riferimento per il
*transfer learning* degli anni successivi.

Il campo recettivo di una pila di strati si calcola con una ricorrenza:

$$
r_\ell = r_{\ell-1} + (k_\ell - 1)\prod_{i<\ell} s_i ,
$$

dove $r_\ell$ è il lato della regione dell'immagine da cui dipende un neurone
dello strato $\ell$, $k_\ell$ è il lato del suo kernel e $s_i$ sono gli stride
degli strati che lo precedono. In particolare, con soli filtri $3\times3$ a
stride $1$ il prodotto vale sempre $1$, e la successione è $r_0=1$, poi $3$,
$5$, $7$: due strati arrivano quindi a $5$, come una $5\times5$, e tre a $7$.
Su questo calcolo si fonda l'intera scelta di VGG.

I parametri di VGG-16, però, non stanno dove ci si aspetterebbe. La rete
ne ha $138\,357\,544$, 2,3 volte quelli di AlexNet, e l’$89{,}4\%$ si trova
ancora nei tre strati densi finali: è il difetto che *Network in Network* aveva
appena mostrato come evitare, e che VGG non corregge.

Gli stessi 138 milioni sono 2,3 volte anche i parametri di una ResNet-152
($60\,192\,808$), che ha centocinquantadue strati contro sedici. Il numero di
strati, quindi, non basta a prevedere il numero dei parametri, e nemmeno quello
delle operazioni, che dipende anche dalla larghezza di ogni strato e dalla
risoluzione a cui lavora. He e colleghi contano le moltiplicazioni-accumulo per
immagine: $11{,}3$ miliardi per ResNet-152, il triplo dei $3{,}8$ di ResNet-50,
ma meno dei $15{,}3$ di VGG-16 {cite}`he2016deep`.
`````

## GoogLeNet e i moduli Inception

Lo stesso anno Google vince la gara di classificazione di ImageNet con
**GoogLeNet** {cite}`szegedy2015going`, che ottiene un errore top-5 del 6,67%,
anch'essa con una combinazione di sette reti. La rete è costruita a partire da
un blocco ingegnoso, detto **modulo Inception**, che sfrutta le convoluzioni
$1\times 1$ di NiN. Il nome GoogLeNet, con la L maiuscola, è un omaggio
dichiarato a LeNet-5.

`````{tab} Elementare
Quanto è grande il motivo che stai cercando: un dettaglio minuscolo o un oggetto
che riempie l'inquadratura? Inception non sceglie. Guarda lo stesso punto con
lenti di misure diverse nello stesso momento, e poi tiene tutti i risultati,
uno accanto all'altro, come chi portasse insieme gli occhiali per vedere da
vicino e quelli per vedere da lontano.

Usare tutte le lenti insieme, però, vorrebbe dire avere troppi numeri da
imparare. Ogni lente, infatti, deve leggere tutte le opinioni raccolte in un
punto, e a metà della rete le opinioni sono centinaia. I numeri da imparare di
una lente si ottengono moltiplicando le caselle del suo quadratino per le
opinioni in entrata e poi per quelle in uscita, e la lente grande ha molte più
caselle delle altre.

Per questo il modulo mette davanti a ogni lente grande la lente di NiN, quella
che guarda un solo punto: [prima questa riassume le opinioni, poi la lente
grande legge il riassunto]{.pt-matita}. Nel primo modulo di GoogLeNet, ad
esempio, la lente da cinque per cinque produce $32$ opinioni. Senza riassunto ne
dovrebbe leggere $192$, e i suoi numeri da imparare sarebbero venticinque
caselle (cinque per cinque) per $192$ opinioni in entrata per $32$ in uscita,
cioè $153\,600$.

Con il riassunto, la lente grande riceve $16$ opinioni invece di $192$, e i
suoi numeri da imparare diventano venticinque per $16$ per $32$, cioè
$12\,800$. Il riassunto stesso, che legge $192$ opinioni e ne scrive $16$, ha
$192$ per $16$ numeri da imparare, cioè $3\,072$. In tutto, per quel ramo del
modulo, i numeri da imparare sono $15\,872$, un decimo di prima.
`````

`````{tab} Superiore
Ogni modulo esegue in parallelo convoluzioni $1\times 1$, $3\times 3$,
$5\times 5$ e un *pooling*, poi concatena le uscite lungo i canali, e in questo
modo elabora l'immagine a più scale simultaneamente. In particolare, [le
convoluzioni $1\times 1$ fungono da collo di bottiglia, che riduce il numero dei
canali prima delle convoluzioni costose]{.pt-matita}. Ne risulta una rete di 22
strati con pesi che, come dichiara l'articolo, ha dodici volte meno parametri
di AlexNet (cioè circa $5$ milioni) e un'accuratezza persino superiore.

Il «dodici volte» dell'articolo è un rapporto e non un conteggio, perché
l'articolo non riporta il totale dei parametri. La sua Tabella 1 ha una colonna
con i parametri strato per strato, la cui somma è $6{,}80$ milioni.
Ricostruendo la rete dai canali della stessa tabella se ne contano invece
$6{,}99$, perché la colonna arrotonda e in qualche riga non è coerente con i
canali: per il primo modulo, ad esempio, dichiara 159 mila parametri, mentre i
canali ne danno 163 mila.

L'implementazione `torchvision.models.googlenet(aux_logits=False)` dichiara a
sua volta $6\,624\,904$ parametri, e la differenza sta nel ramo $5\times5$, che
`torchvision` realizza con un kernel $3\times3$. Attivando i due
**classificatori ausiliari** (i rami intermedi che durante l'addestramento
immettono un segnale di supervisione a metà della rete) si arriva a
$13\,004\,888$, quasi il doppio. Senza i classificatori ausiliari, il rapporto
con i $60\,965\,224$ parametri di AlexNet è quindi compreso fra 8,7 e 9,2, e non
è dodici. Resta un risparmio di quasi un ordine di grandezza, ma il valore
preciso dipende da che cosa si conta.
`````

GoogLeNet riprende anche la seconda idea di NiN, e rinuncia agli strati densi
finali (*fully-connected*) con cui si chiudevano AlexNet e VGG. Al loro posto
calcola la media di ogni mappa (il *global average pooling* di NiN) e passa le
medie a un solo strato lineare, che sceglie la classe. È soprattutto per questo
che GoogLeNet ha così pochi parametri, circa nove volte meno di AlexNet, pur
sbagliando meno.

## ResNet: insegnare alle reti a non dimenticare l'input

Restava un ostacolo: oltre una certa profondità le reti non solo smettevano di
migliorare, ma peggioravano. La spiegazione più ovvia sarebbe che stessero
imparando a memoria le fotografie di addestramento, cioè l’*overfitting*, che
si riconosce perché la rete migliora su quelle fotografie e peggiora su tutte
le altre. Questa spiegazione non regge, perché le reti più profonde sbagliavano
di più anche sulle fotografie di addestramento, che pure avevano già visto. Il
fenomeno prende il nome di **problema di degradazione** (*degradation
problem*), e lo risolve **ResNet** {cite}`he2016deep`, di He, Zhang, Ren e Sun,
che porta la profondità a 152 strati e vince l'edizione 2015 di ImageNet.

Anche qui il numero della classifica si riferisce a una combinazione di reti.
Una singola ResNet-152 ha un errore top-5 del 4,49% sulle fotografie di
validazione, mentre il 3,57% con cui ResNet vince, misurato sulle fotografie
della prova, viene da sei reti di profondità diversa combinate insieme, due
delle quali sono ResNet-152. Una combinazione di questo tipo si chiama
*ensemble*. Di solito la combinazione sbaglia meno di ciascuna delle sue reti,
perché reti diverse sbagliano su immagini diverse; il vantaggio, però, c'è solo
finché i loro errori restano poco correlati.

La competizione prosegue fino al 2017, e l'errore continua a scendere fino al
2,25% dell'ultima edizione.

```{figure} ../figures/residuo-skip-connection.svg
:name: fig-skip-connection
:alt: L'input x di un blocco attraversa due strati peso; una connessione laterale porta lo stesso x, non modificato, fino a un nodo somma che lo aggiunge all'uscita degli strati prima dell'attivazione finale.
:width: 55%

La connessione residua. L'ingresso del blocco (la $\mathbf{x}$ in cima)
scavalca i due strati interni lungo la linea di destra e viene sommato al loro
risultato, che il disegno chiama $\mathcal{F}(\mathbf{x})$: è la scorciatoia.
Solo dopo la somma i numeri passano dalla ReLU.
```

`````{tab} Elementare
L'idea è semplice ({numref}`fig-skip-connection`). Invece di chiedere a un
blocco di strati di ricostruire da capo tutto il segnale, gli si affianca una
"scorciatoia" che porta l'ingresso intatto fino all'uscita, dove viene sommato
al risultato del blocco. In questo modo [il blocco deve imparare solo la
correzione da apportare, e non l'intera risposta]{.pt-matita}. Se non c'è
niente da correggere, il blocco può lasciar passare l'ingresso senza
alterarlo, e aggiungere strati non fa più danni.

Perché prima gli strati in più facessero danni non è del tutto chiaro nemmeno
oggi. Si sa però che una buona soluzione esisteva anche per la rete profonda:
sarebbe bastato che gli strati in più copiassero l'ingresso senza modificarlo,
e la rete profonda avrebbe fatto almeno quanto quella corta. Eppure la rete non
riusciva a trovarla, e la scorciatoia gliela mette a portata di mano.

La somma si può fare solo se i due pezzi hanno la stessa forma, cioè lo stesso
numero di valori, disposti allo stesso modo. Finché il blocco restituisce
un'uscita con la stessa forma dell'ingresso, la condizione è rispettata.

In alcuni passaggi, però, la rete cambia formato: raddoppia le opinioni
raccolte in ogni punto, oppure rimpicciolisce le mappe. Lì i due pezzi hanno
misure diverse, e sommarli è impossibile. La scorciatoia porta allora una
versione riadattata dell'ingresso, che ha anche lei dei numeri da imparare.
L'argomento di prima («se non c'è niente da correggere, il blocco non guasta
niente») qui non vale più: anche la scorciatoia va imparata, e l'ingresso non
passa più intatto da sé. Succede però solo nei pochi passaggi in cui la rete
cambia formato.

Nelle reti più profonde cambia anche l'interno del blocco. Con 256 opinioni per
punto, due lenti consecutive da tre per tre hanno più di un milione di numeri
da imparare: nove caselle per duecentocinquantasei opinioni in entrata per
duecentocinquantasei in uscita, e poi per due, perché le lenti sono due.

Il blocco allora, con la lente che guarda un solo punto, riassume prima le
opinioni riducendole a 64, svolge l'elaborazione vera su queste poche e alla
fine le riporta a 256. L'uscita ha la stessa forma di prima, ma i numeri da
imparare sono diciassette volte di meno. Grazie a questo, e alla media finale
presa da NiN al posto degli strati densi, una rete di centocinquantadue strati
ha meno della metà dei numeri da imparare di VGG, che ha sedici strati.
`````

`````{tab} Superiore
Sia $\mathcal{F}(\mathbf{x})$ la trasformazione calcolata dai due strati
interni. Il **blocco residuo** (*residual block*) calcola

$$
\mathbf{y} = \mathcal{F}(\mathbf{x}, \{\mathbf{W}_i\}) + \mathbf{x},
$$

dove $\mathbf{x}$ è l'input del blocco, $\{\mathbf{W}_i\}$ sono i suoi pesi e
$\mathbf{y}$ è l'uscita, a cui si applica poi la non-linearità. Il blocco
apprende quindi il residuo $\mathcal{F}(\mathbf{x}) = \mathcal{H}(\mathbf{x}) -
\mathbf{x}$ rispetto alla mappa desiderata $\mathcal{H}$, da cui il suo nome.
Osserviamo che [azzerare $\mathcal{F}$ per ottenere l'identità è facile, mentre
ricostruire l'identità da zero non lo è]{.pt-matita}.

Inoltre il termine additivo apre una via diretta al gradiente: lo jacobiano
del blocco è $\mathbf{I} + \partial\mathcal{F}/\partial\mathbf{x}$, quindi
$\partial\mathcal{L}/\partial\mathbf{x} = \partial\mathcal{L}/\partial\mathbf{y} + (\partial\mathcal{F}/\partial\mathbf{x})^{\top}\,\partial\mathcal{L}/\partial\mathbf{y}$,
e il primo addendo arriva intatto qualunque cosa faccia $\mathcal{F}$. Il
calcolo, però, vale se fra una somma e la successiva non c'è altro: la ReLU
applicata dopo l'addizione, come nella forma originale, interrompe la via
diretta.

Per questo nella versione successiva, descritta dagli stessi autori in
*Identity Mappings in Deep Residual Networks* (2016) {cite}`he2016identity`, la
normalizzazione e l'attivazione stanno dentro il ramo $\mathcal{F}$, nella
forma detta *pre-activation*. Lungo una pila di blocchi vale allora
$\mathbf{x}_L = \mathbf{x}_\ell + \sum_{i=\ell}^{L-1}\mathcal{F}(\mathbf{x}_i)$,
e il gradiente rispetto a $\mathbf{x}_\ell$ contiene sempre il termine
$\partial\mathcal{L}/\partial\mathbf{x}_L$, senza alcun fattore moltiplicativo.

La somma presuppone però una condizione che l'equazione non mostra:
$\mathcal{F}(\mathbf{x})$ e $\mathbf{x}$ devono avere la stessa forma. Quando un
blocco raddoppia i canali, o dimezza la risoluzione con uno stride, la somma
produce un errore di dimensione (`RuntimeError`), e non un'approssimazione.
L'articolo prevede questo caso nella sua equazione (2), dove la scorciatoia
applica una proiezione lineare,

$$
\mathbf{y} = \mathcal{F}(\mathbf{x}, \{\mathbf{W}_i\}) + \mathbf{W}_s\mathbf{x},
$$

realizzata come una convoluzione $1\times1$ con lo stesso stride. In
`torchvision` questa proiezione è il modulo `downsample`, che compare solo nel
primo blocco di uno stage, e solo dove serve.

In una ResNet-50 il primo blocco del primo stage ha questo modulo, perché la
sua struttura a collo di bottiglia quadruplica i canali da 64 a 256; in una
ResNet-18 lo stesso blocco non lo ha, perché lì la forma non cambia affatto.
Dove il `downsample` è presente, l'argomento secondo cui basta azzerare
$\mathcal{F}$ per ottenere l'identità smette di valere, poiché la scorciatoia
non è più l'identità, ma una trasformazione con pesi da imparare.

Le versioni profonde, poi, non impilano il blocco residuo nella forma a due
convoluzioni. Da ResNet-50 in su si usa il blocco a **collo di bottiglia**
(*bottleneck*), formato da tre convoluzioni al posto di due: una $1\times1$ che
riduce i canali, una $3\times3$ che opera nello spazio ridotto e una $1\times1$
che li riporta al numero di partenza.

Qui la convoluzione $1\times1$ di NiN serve a un secondo scopo: ridurre il
numero di pesi. Con 256 canali in ingresso, ad esempio, due convoluzioni
$3\times3$ da $256$ a $256$ richiedono $2\cdot 9\cdot 256^2 = 1\,179\,648$
pesi, mentre una $1\times1$ ($256\to64$), una $3\times3$ ($64\to64$) e una
$1\times1$ ($64\to256$) ne richiedono $16\,384 + 36\,864 + 16\,384 = 69\,632$,
diciassette volte meno. Per questo una rete di 152 strati ha $60$ milioni di
parametri, meno della metà di VGG-16, che ha sedici strati.

Spiegare la degradazione con la via diretta al gradiente è l'equivoco più
diffuso a proposito di ResNet. Gli autori, infatti, escludono
espressamente questa spiegazione: le reti *plain* (senza scorciatoie) con cui
fanno il confronto erano addestrate con batch normalization, e i loro gradienti
all'indietro avevano norme né troppo piccole né troppo grandi. Il problema che
le connessioni residue risolvono è quindi di ottimizzazione, e non di gradiente
che svanisce; il meccanismo preciso per cui funzionano resta oggetto di studio.
`````

## DenseNet: se una scorciatoia funziona, prendile tutte

La connessione residua apre una strada che nel 2017 Gao Huang e colleghi, fra
Cornell, Tsinghua e Facebook AI Research, percorrono fino in fondo con
**DenseNet** {cite}`huang2017densely`. L'articolo fu premiato (a pari merito
con un altro lavoro) come il migliore della CVPR, il congresso principale della
visione artificiale.

ResNet somma l'input all'uscita del blocco, mentre DenseNet li affianca. In un
**blocco denso** (*dense block*) ogni strato riceve le feature di tutti gli
strati precedenti, messe una accanto all'altra invece che sommate; questa
operazione si chiama *concatenazione*. L'aggettivo *denso* si riferisce qui ai
collegamenti fra gli strati, perché ognuno è collegato a tutti i precedenti. Lo
strato denso delle reti convoluzionali è un'altra cosa: è lo strato in cui ogni
neurone è collegato a tutti gli ingressi.

```{figure} ../figures/blocco-denso.svg
:name: fig-blocco-denso
:alt: "Blocco denso con tre strati: archi di concatenazione portano l'input e l'uscita di ogni strato a tutti i nodi di concatenazione successivi, dove le feature vengono affiancate lungo i canali prima di entrare nello strato seguente."
:width: 100%

Il blocco denso: ogni strato riceve, affiancate, le feature di tutti gli
strati precedenti, mentre nel blocco residuo c'è una sola scorciatoia. Le mappe
che uno strato produce, una per filtro, sono i suoi *canali*: affiancarle è
concatenare i canali invece di sommarli, e nel disegno ogni strato ne aggiunge
alla pila un numero fisso, sempre lo stesso, che si chiama $k$.
```

`````{tab} Elementare
Se una scorciatoia che porta l'ingresso intatto fino all'uscita funziona così
bene, perché limitarsi a una? In un blocco denso ogni strato riceve tutte le
mappe prodotte prima di lui, messe semplicemente una accanto all'altra
({numref}`fig-blocco-denso`). È come una chat di gruppo in cui chi scrive un
nuovo messaggio ha sotto gli occhi l'intera conversazione: nessuna informazione
va riassunta o ricostruita, basta rileggerla.

Poiché ogni strato può contare su tutto il lavoro già fatto, [gli basta
aggiungere poco di suo, poche mappe nuove alla volta, e la rete resta
sorprendentemente snella]{.pt-matita}.

Due mappe, però, si possono affiancare solo se hanno la stessa misura, e per
questo la conversazione non prosegue all'infinito: ogni tanto la rete la chiude,
rimpicciolisce tutte le mappe e ne comincia una nuova. Lo svantaggio è lo
stesso delle chat: la cronologia si allunga, ogni strato ne conserva una copia
propria, e la memoria occupata cresce molto più in fretta del numero di strati.
Si può anche evitare che ogni strato tenga la sua copia, e rimettere insieme la
cronologia ogni volta che serve: la memoria cresce allora allo stesso ritmo
degli strati, ma rimetterla insieme ogni volta richiede tempo.
`````

`````{tab} Superiore
Lo strato $\ell$-esimo di un blocco denso calcola

$$
\mathbf{x}_\ell = H_\ell\!\left([\mathbf{x}_0, \mathbf{x}_1, \dots,
\mathbf{x}_{\ell-1}]\right),
$$

dove $[\cdot]$ indica la concatenazione lungo i canali, $\mathbf{x}_0$ è
l'input del blocco e $H_\ell$ è la sequenza batch normalization → ReLU →
convoluzione $3\times 3$. Ogni strato produce solo $k$ mappe nuove, un
numero detto **tasso di crescita** (*growth rate*), tipicamente $k=12$ o $k=32$;
qui $k$ conta mappe, e non è il lato del kernel. Lo strato $\ell$ riceve quindi
$k_0 + k(\ell-1)$ canali, dove $k_0$ è il numero di canali dell'input.

[Grazie al riuso delle feature la rete richiede pochi parametri]{.pt-matita}: a
parità di accuratezza su ImageNet, ne usa all'incirca la metà di una ResNet
comparabile. La concatenazione, inoltre, offre a ogni strato un percorso
diretto attraverso cui lo raggiunge il gradiente della loss. Poiché concatenare
richiede mappe della stessa dimensione spaziale, i blocchi densi sono separati
da **strati di transizione** (*transition layers*), formati da una convoluzione
$1\times 1$ e da un pooling, che dimezzano la risoluzione.

Lo svantaggio è la memoria richiesta durante l'addestramento. In
un'implementazione ingenua le attivazioni concatenate crescono con il quadrato
della profondità del blocco, e a parità di accuratezza una ResNet occupa un po’
meno memoria. Le implementazioni parsimoniose ricalcolano le concatenazioni
invece di conservarle: in questo modo riportano la crescita a lineare e
ribaltano il confronto, ma il risparmio di memoria richiede più tempo di
calcolo.
`````

## Separare lo spazio dai canali: la convoluzione che sta in un telefono

Da LeNet a DenseNet la corsa è andata verso l'alto: più strati, più
connessioni, più accuratezza, e i risparmi di calcolo servivano soprattutto a
costruire reti più grandi. Attorno al 2016, però, una parte della ricerca
rovescia la domanda, e si chiede quanto calcolo si possa risparmiare a parità
di accuratezza. Dalla risposta dipende se la visione artificiale può uscire dai
centri di calcolo ed entrare in un telefono, in una telecamera, in
un'automobile. La risposta più fruttuosa viene da un'osservazione sulla
convoluzione stessa.

`````{tab} Elementare
Una convoluzione ordinaria svolge due compiti in una volta sola, e non ce ne
accorgiamo proprio perché li svolge insieme. Il primo è guardarsi intorno:
prendere un quadratino di $3\times3$ pixel e cercarvi una forma. Il secondo è
mettere d'accordo i canali, combinando in una nuova opinione ciò che dicono
tutte le opinioni raccolte in quel punto (il bordo, il colore, la trama).

L'idea è separare i due compiti. Prima ci si guarda intorno, ma un canale alla
volta: ogni opinione viene esaminata da sola nel suo quadratino, senza
mescolarsi con le altre. Poi si mettono d'accordo i canali con una lente che
guarda un solo punto: è la convoluzione $1\times1$ di *Network in
Network*, che qui trova il suo impiego più importante.

Il risultato ha la stessa forma di prima, ma i numeri da imparare sono molti di
meno. Ad esempio, con un quadratino di tre per tre, 64 opinioni in entrata e 128
in uscita, si passa da $73\,728$ numeri a $8\,768$, cioè poco più di otto volte
di meno.

Più sono le opinioni in uscita, più il risparmio si avvicina a nove volte, ma
senza mai superarle. La convoluzione ordinaria, infatti, ha nove volte i numeri
della sola parte che mette d'accordo le opinioni ($64 \times 128$), mentre
quella separata ha questa parte più un piccolo resto ($9 \times 64$), e il resto
non sparisce.

Il risparmio nasce dal modo in cui si contano i pesi. Nella versione ordinaria
ogni combinazione di «quale pixel del quadratino», «quale opinione di partenza»
e «quale opinione di arrivo» ha il suo peso, e le lunghezze dei tre elenchi si
moltiplicano fra loro: $9 \times 64 \times 128$. [Con la separazione, due dei
tre fattori si sommano anziché moltiplicarsi]{.pt-matita}: $9 \times 64$, più
$64 \times 128$.

Qualcosa, però, si perde: le combinazioni che mescolavano in un colpo solo il
posto nel quadratino e l'opinione di partenza adesso si ottengono in due tempi,
e non tutte si possono ottenere così. Nella pratica quasi tutte quelle
combinazioni ripetevano ciò che dicevano già le altre, e per questo
l'accuratezza ne risente pochissimo. Su
questo mattone sono costruite molte delle reti che girano sui telefoni, a
partire da una famiglia di reti di Google che si chiama MobileNet.
`````

`````{tab} Superiore
Una convoluzione standard $k \times k$ da $C_{\text{in}}$ a $C_{\text{out}}$
canali ha $k^2 C_{\text{in}} C_{\text{out}}$ pesi e richiede, per ogni pixel
d'uscita, altrettante moltiplicazioni-accumulo. La **convoluzione separabile in
profondità** (*depthwise separable convolution*) la fattorizza in due passi:

1. **depthwise**: una convoluzione $k \times k$ applicata a ciascun canale
   separatamente (in PyTorch, `groups=C_in`), con $k^2 C_{\text{in}}$ pesi;
   filtra nello spazio senza mescolare i canali;
2. **pointwise**: una convoluzione $1 \times 1$ da $C_{\text{in}}$ a
   $C_{\text{out}}$, con $C_{\text{in}} C_{\text{out}}$ pesi; mescola i canali
   senza considerare i pixel vicini.

Il rapporto fra i due costi è

$$
\frac{k^2 C_{\text{in}} C_{\text{out}}}
{k^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}}}
= \frac{k^2 C_{\text{out}}}{k^2 + C_{\text{out}}}
\;\xrightarrow[\;C_{\text{out}} \to \infty\;]{}\; k^2 ,
$$

cioè [il risparmio tende a $k^2$, che per i filtri $3\times3$ vale
$9$]{.pt-matita}. La convergenza, però, è lenta: con $C_{\text{out}}=32$ il
rapporto vale $7{,}0$, cioè il 78% del limite; con $128$ canali vale $8{,}4$, e
con $256$ ancora soltanto $8{,}7$. In altri termini, il fattore nove è un
valore asintotico, e con 128 canali in uscita si resta apprezzabilmente al di
sotto.

Il guadagno deriva da una fattorizzazione del kernel. La convoluzione separabile
in profondità, infatti, coincide con la convoluzione piena il cui kernel è
vincolato alla forma $K_{f,c,m,n} = P_{f,c}\,D_{c,m,n}$, con gli indici della
{doc}`sezione sulle reti convoluzionali <reti-convoluzionali>` ($f$ il filtro,
$c$ il canale, $(m,n)$ la posizione nel kernel). Il kernel si compone quindi di
un filtro spaziale $D_c$ per ogni canale e di una matrice di mescolamento
$\mathbf{P}$, uguale in tutte le posizioni.

Il tensore d'uscita ha la stessa forma, ma si perdono le combinazioni
spazio-canale che non ammettono questa fattorizzazione. Howard e colleghi
misurano quanto si perde: su ImageNet la MobileNet separabile raggiunge
un'accuratezza del 70,6%, contro il 71,7% della stessa rete con convoluzioni
piene, ed esegue otto volte e mezzo meno moltiplicazioni-accumulo
{cite}`howard2017mobilenets`.

L'idea si deve a Laurent Sifre, che la sviluppò nel 2013 durante un tirocinio a
Google Brain e la provò su AlexNet; Inception V1 e V2 la usavano già come primo
strato {cite}`chollet2017xception`. È **MobileNet**
{cite}`howard2017mobilenets` a farne la struttura portante di una famiglia di
reti pensate per essere eseguite direttamente sui dispositivi, come i telefoni.
La famiglia ha due iperparametri espliciti, un moltiplicatore di larghezza e uno
di risoluzione, che permettono di scendere lungo la curva costo-accuratezza
verso reti più leggere.

**Xception** {cite}`chollet2017xception` porta la stessa idea al limite dentro
un'architettura in stile Inception, e la interpreta come l'ipotesi estrema che
le correlazioni spaziali e quelle fra canali si possano trattare in modo del
tutto separato.

**MobileNetV2** {cite}`sandler2018mobilenetv2` aggiunge un elemento che si usa
ancora oggi: il **residuo invertito** (*inverted residual*) con collo di
bottiglia lineare. Il blocco *espande* i canali con una $1\times1$, applica la
depthwise nello spazio espanso e poi *ricomprime* i canali con un'altra
$1\times1$, senza non-linearità finale, perché una ReLU applicata in uno spazio
a poche dimensioni distrugge informazione che non si può recuperare. La
connessione residua collega i due estremi stretti anziché quelli larghi, cioè
all'opposto di ResNet, per contenere il consumo di memoria. Questo blocco, detto
**MBConv**, è il mattone di cui è fatta la rete base di EfficientNet.

Un risparmio analogo si può ottenere anche in un altro modo. Il *Fire module* di
**SqueezeNet** {cite}`iandola2016squeezenet` alterna uno strato di *squeeze* a
$1\times1$, che riduce i canali, e uno di *expand*, che li riespande con un
misto di $1\times1$ e $3\times3$. In questo modo SqueezeNet raggiunge
l'accuratezza di AlexNet con cinquanta volte meno parametri.
`````

Il calcolo si può rifare in PyTorch, contando i parametri di una convoluzione
ordinaria e di una separabile con le stesse misure.

```python
import torch
import torch.nn as nn

C_IN, C_OUT, K, H, W = 64, 128, 3, 56, 56
x = torch.randn(1, C_IN, H, W)

# convoluzione ordinaria: ogni filtro guarda tutti i canali in una volta sola
ordinaria = nn.Conv2d(C_IN, C_OUT, K, padding=1, bias=False)

# separabile: prima la parte spaziale, un filtro per canale (groups=C_IN),
# poi la parte fra i canali, una 1x1 che li rimescola
separabile = nn.Sequential(
    nn.Conv2d(C_IN, C_IN, K, padding=1, groups=C_IN, bias=False),   # depthwise
    nn.Conv2d(C_IN, C_OUT, 1, bias=False),                          # pointwise
)

def parametri(m):
    return sum(p.numel() for p in m.parameters())

print("stessa forma in uscita:", ordinaria(x).shape == separabile(x).shape,
      tuple(separabile(x).shape))
print(f"parametri, ordinaria : {parametri(ordinaria):>8,}")
print(f"parametri, separabile: {parametri(separabile):>8,}")
print(f"risparmio            : {parametri(ordinaria) / parametri(separabile):.2f}x")

teorico = (K * K * C_OUT) / (K * K + C_OUT)
print(f"previsto dalla formula: {teorico:.2f}x   (limite: {K * K}x)")
```

```text
stessa forma in uscita: True (1, 128, 56, 56)
parametri, ordinaria :   73,728
parametri, separabile:    8,768
risparmio            : 8.41x
previsto dalla formula: 8.41x   (limite: 9x)
```

I pesi scendono quindi da $73\,728$ a $8\,768$, cioè $8{,}41$ volte di meno, e
il risultato ha la stessa forma di prima. Il rapporto stampato coincide fino
all'ultima cifra con quello previsto dalla formula, perché in questo calcolo non
c'è niente di sperimentale: è aritmetica.

L'errore più comune di chi progetta reti per il telefono è dimenticare che il
fattore nove riguarda i pesi e le moltiplicazioni, e non i secondi di
esecuzione. La convoluzione che filtra un canale alla volta, infatti, esegue
pochissime operazioni per ogni dato che deve leggere dalla memoria, e il tempo
si consuma più nel trasferire i dati che nell'elaborarli. Su una macchina
reale, quindi, il guadagno misurato è una frazione di quello teorico, e a volte
è nullo. Per questo le architetture destinate ai dispositivi si valutano
misurandone il tempo di esecuzione, e non contando le operazioni.

## Progettare architetture: dall'artigianato al metodo

Dal 2012 al 2016 la progettazione delle architetture è stata in gran parte un
artigianato d'alta scuola, fatto di intuizioni individuali provate e riprovate
su ImageNet con settimane di calcolo su GPU. In seguito la progettazione
diventa un metodo, e procede in due direzioni. La prima sposta la domanda da
*quale* rete disegnare a *come farla crescere*: è la domanda di
**EfficientNet** {cite}`tan2019efficientnet`, che nel 2019 le dà una risposta
precisa, il *compound scaling*.

`````{tab} Elementare
Per fare una torta grande il doppio non si raddoppia solo la farina: si
aumentano tutti gli ingredienti in proporzione, altrimenti il risultato è
immangiabile. Anche una rete ha i suoi ingredienti, e può crescere in tre modi:
con più strati (la profondità), con più lenti per strato (la larghezza) e con
immagini d'ingresso più grandi (la risoluzione).

Invece di puntare tutto su uno solo, [EfficientNet li fa crescere insieme, in
proporzioni fisse trovate una volta per tutte]{.pt-matita}: ogni volta che si
accetta di raddoppiare i calcoli, la profondità aumenta di circa il 20%, la
larghezza del 10% e la risoluzione del 15%.

Per un raddoppio sembrano aumenti minuscoli, eppure bastano, perché i tre
aumenti si moltiplicano fra loro e due di essi contano al quadrato. La
risoluzione conta al quadrato perché l'immagine cresce sia in larghezza sia in
altezza; le lenti perché, quando sono di più, ciascuna ha anche più opinioni da
leggere. Moltiplicando 1,2 per 1,1 per 1,1 per 1,15 per 1,15 si ottiene 1,92,
poco meno di due, come si voleva. Ripetendo la ricetta nasce una famiglia di
reti, dalla più piccola, adatta a un telefono, alla più grande.
`````

`````{tab} Superiore
Il *compound scaling* fissa i fattori di crescita come

$$
d = \alpha^{\phi}, \qquad w = \beta^{\phi}, \qquad r = \gamma^{\phi},
\qquad \text{con } \alpha \cdot \beta^{2} \cdot \gamma^{2} \approx 2,
$$

dove $d$, $w$ e $r$ sono i moltiplicatori di profondità, larghezza e
risoluzione rispetto alla rete di partenza, $\phi$ è il *coefficiente composto*
(*compound coefficient*), che stabilisce le risorse di calcolo disponibili, e
le costanti $\alpha=1{,}2$, $\beta=1{,}1$, $\gamma=1{,}15$ si determinano con
una piccola grid search sulla rete base.

Poiché i FLOPs crescono come $\alpha \cdot \beta^2 \cdot \gamma^2$ elevato a
$\phi$, il vincolo fa sì che [ogni incremento unitario di $\phi$ raddoppi
all'incirca i FLOPs]{.pt-matita}. A partire dalla rete base EfficientNet-B0, il
compound scaling genera la famiglia B1–B7, che a parità di accuratezza su
ImageNet usa fino a quasi un ordine di grandezza di parametri in meno rispetto
alle CNN precedenti.
`````

La seconda direzione consiste nell'automatizzare la progettazione stessa: nella
**ricerca automatica di architetture** (*neural architecture search*) è un
algoritmo a disegnare la rete. L'algoritmo non prova tutte le reti possibili,
cosa che sarebbe impossibile, ma ne prova alcune, osserva quali funzionano
meglio e da quelle ricava le prossime da provare. La rete base di EfficientNet,
ad esempio, è stata trovata in questo modo.

La storia delle architetture non è conclusa. Dal 2020 i **Vision Transformer**
{cite}`dosovitskiy2021image` hanno dimostrato di poter competere con le CNN
quando i dati sono abbondanti. Applicano alle immagini il Transformer,
un'architettura nata per il linguaggio e basata sull’attenzione, che qui è il
nome di un meccanismo preciso e non la parola di tutti i giorni. Oggi, nella
visione artificiale, le due famiglie convivono e si scambiano idee, come
racconta la {doc}`sezione sui Vision Transformer e i
modelli multimodali </Transformers/multimodalita>`.

## L'architettura decide dove passa l'informazione

Nessuna di queste reti si è affermata solo grazie a più esempi o a più GPU.
[Ogni progresso è nato da un'idea su come far circolare l'informazione dentro
la rete]{.pt-matita}: dove farla passare, dove farle saltare degli strati, dove
ricongiungerla con sé stessa.

Molte di quelle idee, inoltre, rispondevano a un vincolo di costo: non alla
domanda «come rendo la rete più grande?», ma alla domanda «come riduco il
costo?». Ne sono esempi i collegamenti risparmiati fra uno strato e l'altro di
LeNet, la rete divisa fra le due schede di AlexNet, il *global average pooling*
di NiN, il collo di bottiglia che riduce i canali prima della convoluzione
grande, in Inception e in ResNet, e la convoluzione separata in due tempi di
MobileNet.

A parità di dati e di calcolo, l'architettura cambia l'accuratezza che si
riesce a raggiungere. Quanto l'architettura conti rispetto a una maggiore
quantità di dati o di calcolo è un'altra domanda, a cui rispondono le leggi di
scala della {doc}`sezione sui grandi modelli di linguaggio </Transformers/llm>`.
Secondo quelle leggi, all'interno di una stessa famiglia di modelli ed entro
limiti ragionevoli, l'errore dipende soprattutto dalla scala (parametri, dati,
calcolo) e poco dai dettagli della forma, come il rapporto fra profondità e
larghezza {cite}`kaplan2020scaling`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- LeNet-5 (1998): una piccola lente scorre sull'immagine un pezzetto alla
  volta, sempre la stessa in ogni punto, e la rete impara così a leggere le
  cifre scritte a mano.
- AlexNet (2012): la stessa idea in grande, con molti più strati e molte più
  lenti, addestrata su schede grafiche. Usa la ReLU, la regola semplice che
  sotto lo zero spegne il neurone e sopra lascia passare il numero così com'è,
  e due accorgimenti contro l'apprendimento a memoria: spegnere neuroni a caso
  a ogni passata e non mostrare mai la stessa fotografia due volte nello stesso
  modo. Nel 2012 vince ImageNet e convince tutti.
- NiN (2013): una lente che guarda un solo punto ma legge tutte le opinioni
  raccolte lì e le combina; e una parte finale che, invece di enormi strati
  densi, ha una mappa per categoria e sceglie quella che ha risposto più forte.
- VGG (2014): il principio dei mattoncini Lego, con molte lenti piccole e
  uguali impilate una dopo l'altra al posto di poche lenti grandi. Il risparmio,
  però, riguarda le lenti: quasi nove decimi dei suoi centotrentotto
  milioni di numeri stanno negli enormi strati densi con cui la rete si chiude,
  quelli che NiN aveva appena mostrato come eliminare.
- Inception/GoogLeNet (2014): lo stesso punto guardato nello stesso momento con
  lenti di misure diverse, e i numeri da imparare contenuti grazie alla lente
  che guarda un punto solo.
- ResNet (2015): la scorciatoia porta l'ingresso intatto fino all'uscita, dove
  viene sommato al risultato del blocco; al blocco resta da imparare solo la
  correzione, e così si addestrano reti di centinaia di strati. Dove la rete
  cambia formato i due pezzi non si possono sommare, e la scorciatoia porta una
  versione riadattata dell'ingresso, che ha anche lei dei numeri da imparare.
- DenseNet (2017): tutte le scorciatoie invece di una sola, come in una chat di
  gruppo in cui ogni strato ha sotto gli occhi l'intera conversazione (pochi
  numeri da imparare, e molta memoria se ogni strato ne tiene una copia).
- La convoluzione separabile non svolge più insieme i due compiti: prima si
  guarda intorno un canale alla volta, poi mette d'accordo i canali con la lente
  che guarda un punto solo. L'uscita ha la stessa forma e i pesi sono poco più
  di otto volte di meno (nove volte è il limite, e ci si avvicina solo con
  moltissime opinioni in uscita): è il mattone delle reti che girano su un
  telefono, a partire da MobileNet (2017).
- Dopo l'artigianato arriva il metodo: EfficientNet fa crescere insieme
  profondità, larghezza e dimensione delle immagini, come gli ingredienti di una
  torta, e la ricerca automatica delle architetture disegna la rete al posto
  nostro.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- LeNet-5 (1998): la convoluzione applicata alla lettura delle cifre, con
  connettività locale, pesi condivisi e sottocampionamento.
- AlexNet (2012): ReLU, dropout e GPU portano le CNN a vincere ImageNet.
- NiN (2013): convoluzioni $1\times 1$ come piccola rete applicata pixel per
  pixel, e *global average pooling* al posto degli strati densi.
- VGG (2014): profondità ottenuta impilando soli filtri $3\times 3$ (campo
  recettivo $r_\ell = r_{\ell-1} + (k_\ell-1)\prod_{i<\ell}s_i$), ma con
  $138$ milioni di parametri, l’$89{,}4\%$ dei quali nei tre strati densi
  finali.
- Inception/GoogLeNet (2014): elaborazione a più scale in parallelo, con
  colli di bottiglia $1\times 1$.
- ResNet (2015): la connessione residua
  $\mathbf{y}=\mathcal{F}(\mathbf{x})+\mathbf{x}$ rende addestrabili reti di
  centinaia di strati; dove le forme non coincidono la scorciatoia applica una
  proiezione $\mathbf{W}_s\mathbf{x}$, e dalla ResNet-50 in su il blocco è a
  collo di bottiglia ($1\times1$, $3\times3$, $1\times1$).
- DenseNet (2017): ogni strato riceve, concatenate, le feature di tutti i
  precedenti (pochi parametri; molta memoria, se le concatenazioni si
  conservano invece di ricalcolarle).
- La convoluzione separabile in profondità (MobileNet, Xception) fattorizza
  la convoluzione in una *depthwise* ($k^2 C_{\text{in}}$ pesi) e una
  *pointwise* $1\times1$ ($C_{\text{in}}C_{\text{out}}$ pesi): il costo scende
  di un fattore $k^2 C_{\text{out}} / (k^2 + C_{\text{out}}) \to k^2$.
  MobileNetV2 vi aggiunge il residuo invertito con collo di bottiglia lineare
  (MBConv), che è il blocco base di EfficientNet.
- Dopo l'artigianato, il metodo: il compound scaling di EfficientNet fa
  crescere insieme profondità, larghezza e risoluzione, e la *neural
  architecture search* automatizza la progettazione.
```
`````

Il tronco convoluzionale di queste reti non serve soltanto a ImageNet: gli
stessi strati possono essere condivisi da più compiti, come accade
nell’{doc}`apprendimento multi-compito <multi-compito>`.

[^zip1989]: Il sistema riconosceva le cifre dei codici postali ritagliate
    dalle buste dal servizio postale statunitense
    {cite}`lecun1989backpropagation`.

[^annotatore]: Il 5,1% è la prova di Andrej Karpathy, che nel 2014 si
    addestrò al compito su 500 fotografie e poi ne classificò 1500
    {cite}`russakovsky2015imagenet`. Un secondo annotatore, addestrato su 100
    fotografie e provato su 258, sbagliò il 12,0%. Due persone sono troppo
    poche per una misura della "prestazione umana" in generale: il 5,1% dà
    un ordine di grandezza.
