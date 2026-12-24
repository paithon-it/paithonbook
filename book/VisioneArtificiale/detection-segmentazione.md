---
titolo_ricerca: "Object detection e segmentazione delle immagini"
descrizione: "Come una rete trova gli oggetti in una foto: riquadri, ancore, IoU
  e mAP, la famiglia YOLO e il passaggio dal riquadro alla sagoma con la
  segmentazione."
---
# Object detection e segmentazione

Un'auto a guida autonoma si avvicina a un incrocio. Una rete di
classificazione, come quelle viste finora, può dirle soltanto che
*nell'immagine c'è un pedone*: un'informazione vera, ma che all'auto non
serve. Per frenare in tempo, l'auto deve sapere dove si trova il pedone, se è
uno solo o se sono tre, se la figura sulla destra è un ciclista e, se serve,
anche quale sagoma esatta occupa sull'asfalto. La classificazione risponde alla
domanda «che cosa c'è»; il rilevamento e la segmentazione rispondono anche alle
domande «dove si trova, nella foto» e «con quali contorni».

## Dalla classificazione al riquadro

Passare dalla classificazione alla localizzazione vuol dire passare dalla frase
«in questa foto c'è un gatto» alla frase «il gatto sta in *quel* rettangolo».
Il compito prende il nome di **rilevamento di oggetti** (*object detection*):
per ogni oggetto presente nell'immagine, la rete deve produrre insieme un
riquadro e un'etichetta.

```{figure} ../figures/classification-detection-segmentation.svg
:name: fig-tre-uscite
:alt: "La stessa scena, un cane e una palla su un prato, trattata da tre compiti diversi. Nella classificazione l'uscita è una sola etichetta per l'intera immagine, «cane». Nella detection sono due riquadri, uno attorno al cane e uno attorno alla palla, ciascuno con la sua etichetta e la sua confidenza. Nella segmentazione ogni pixel prende un colore secondo la categoria a cui appartiene, sfondo compreso: il cane in terracotta, la palla in ocra, il prato in teal."
:width: 100%

Stessa foto, tre uscite: classificazione, rilevamento e segmentazione
semantica, cioè tre dei quattro compiti classici. Da sinistra a destra cresce
la precisione della risposta.
```

Ogni passo della progressione di {numref}`fig-tre-uscite` fa crescere il costo
dell'annotazione, come si è visto fra i {doc}`compiti della visione <overview>`.
Un'etichetta per foto si scrive in un secondo; un riquadro va tracciato
trascinando il mouse; una maschera, che va disegnata pixel per pixel, richiede
minuti per ogni immagine. Per questo è spesso il costo delle etichette, e non
l'architettura, a decidere quale dei tre compiti si può affrontare in pratica.

`````{tab} Elementare

Prendi un pennarello, cerchia in una foto ogni oggetto che ti interessa e
scrivigli accanto un nome: "auto", "cane", "semaforo". Il cerchio, in realtà, è
un rettangolo, e si chiama **bounding box** (la "cornice"); il nome è la classe
dell'oggetto. Un rilevatore fa la stessa cosa in automatico, per molti oggetti
insieme, e per ciascuno stima tre cose: *dove* tracciare la cornice, *che cosa*
c'è dentro e *quanto ne è sicuro*. La sicurezza è un numero fra 0 e 1, che dice
quanto il rilevatore crede che dentro la cornice ci sia davvero qualcosa.

[La terza stima serve perché nessuno ha detto al rilevatore quante cornici
disegnare]{.pt-matita}. In una foto di strada gli oggetti possono essere due
come quaranta, e il rilevatore non lo sa prima di guardare. Per questo tiene
pronte moltissime cornici, sparse su tutta la foto, e per ciascuna dà una
risposta, sapendo che per la grande maggioranza delle cornici la risposta
giusta è "qui non c'è niente".

Durante l'apprendimento, per ogni foto il rilevatore riceve tre penalità, che
si sommano: una per la cornice storta, una per il nome sbagliato e una per la
sicurezza mal riposta, cioè per aver detto «qui c'è qualcosa» dove c'era
soltanto asfalto, o il contrario.

Le tre penalità, però, non hanno lo stesso peso, e i pesi si fissano prima di
cominciare. In uno dei primi rilevatori, ad esempio, l'errore sulla cornice di
un oggetto vero contava dieci volte più di una piccola sicurezza data a una
casella vuota, cioè a una zona della foto in cui non c'è niente. Le caselle
vuote sono migliaia, e se contassero quanto le altre il rilevatore imparerebbe
la scorciatoia più comoda: rispondere "niente" dappertutto, e avere quasi
sempre ragione.

`````

`````{tab} Superiore

Per ogni oggetto la rete predice un vettore $(x, y, w, h, c, p_{\text{obj}})$,
formato dalle coordinate del centro e dalle dimensioni del riquadro, dalla
classe $c$ e da una confidenza $p_{\text{obj}} \in [0,1]$, che stima se nel
riquadro ci sia un oggetto.

L'addestramento minimizza una loss composita, somma di tre termini: un termine
di localizzazione, cioè l'errore sulle coordinate (tipicamente la *smooth L1*
o una IoU-loss); un termine di classificazione, cioè la cross-entropy sulla
classe; e un termine di **objectness**, che supervisiona la confidenza,
spingendola verso l'alto dove c'è un oggetto e verso zero sullo sfondo. In
YOLOv1 e YOLOv2 il bersaglio dell'objectness non era fisso a uno: era la IoU
fra riquadro predetto e riquadro vero (l'area in comune divisa per quella
coperta in tutto), e in questo modo il punteggio incorporava anche la qualità
della localizzazione. In YOLOv3 il bersaglio è fisso a uno, YOLOv5 torna alla
IoU, e da YOLOv8 in poi il termine di objectness scompare. In formula, la loss
unisce i tre termini così:

$$
\mathcal{L} = \mathcal{L}_{\text{obj}} + \mathcal{L}_{\text{cls}} + \lambda \,\mathcal{L}_{\text{box}} .
$$

Il coefficiente $\lambda$ bilancia la localizzazione e il riconoscimento. YOLO,
in realtà, usa due coefficienti, e il secondo ($\lambda_{\text{noobj}} = 0{,}5$,
contro $\lambda_{\text{coord}} = 5$) serve a ridurre il contributo delle
moltissime celle vuote. Si tratta di un primo rimedio allo squilibrio fra
oggetti e sfondo, che la *focal loss* affronta in modo sistematico.

Quella descritta è la parametrizzazione di YOLO. Nella famiglia Faster R-CNN
il termine di objectness non scompare, ma cambia posto. Nel primo stadio, la
*Region Proposal Network*, c'è proprio un termine di objectness: ogni ancora,
cioè ogni riquadro di partenza predefinito, viene classificata in modo binario
come oggetto o sfondo, e il termine di regressione è attivo soltanto sulle
ancore positive. Il termine manca invece nella testa del secondo stadio, dove
la confidenza coincide con il punteggio softmax della classe, perché lì lo
sfondo è trattato come una classe in più.

Un'immagine può contenere un numero variabile di oggetti, e [gestire questa
cardinalità, che non si conosce in anticipo, è il problema centrale
nell'architettura di un rilevatore]{.pt-matita}.

`````

## Due stadi contro uno stadio

Storicamente i rilevatori si dividono in due famiglie, che rappresentano un
classico compromesso fra accuratezza e velocità. I rilevatori della prima
famiglia procedono in due passi: propongono le zone dell'immagine in cui
conviene cercare, e poi esaminano ciascuna zona per stabilire che cosa contiene
e per correggerne il riquadro. Quelli dell'altra famiglia fanno tutto in un
passo solo.

```{figure} ../figures/yolo-2016.svg
:name: fig-yolo
:alt: "Un'immagine coperta da una griglia sette per sette entra una sola volta in una rete convoluzionale, che produce direttamente i riquadri degli oggetti con le rispettive classi. Non c'è nessuna fase separata di proposta delle regioni: ogni cella della griglia è responsabile degli oggetti il cui centro le cade dentro."
:width: 92%

L'approccio a stadio singolo, cioè una sola passata sull'immagine. La griglia
è una divisione di responsabilità decisa in anticipo, non una ricerca.
```

Consideriamo prima la seconda famiglia, quella della passata unica, perché
{numref}`fig-yolo` mostra con evidenza che cosa si guadagna e che cosa si
perde. Il guadagno è la velocità: una sola passata rende possibile il
funzionamento in tempo reale. La perdita, invece, si vede nella griglia
disegnata sopra la foto.

La griglia è una divisione del lavoro stabilita prima di guardare l'immagine:
ogni cella è responsabile degli oggetti che le cadono dentro. A ogni cella,
però, si assegna in partenza un numero fisso di riquadri, due nel primo YOLO,
e quindi più oggetti piccoli e ammassati nella stessa cella devono
contenderseli. Il terzo passerotto di uno stormo, ad esempio, non trova un
riquadro a disposizione.

`````{tab} Elementare

I rilevatori a due stadi lavorano come un revisore scrupoloso. Prima segnano
alcune zone "sospette", in cui *potrebbe* esserci qualcosa; poi guardano con
calma dentro ciascuna, per decidere che cosa contiene e per correggere la
cornice. Sono più lenti, e per anni sono stati anche i più precisi.

I rilevatori a uno stadio fanno tutto in un colpo solo: un'unica passata
sull'immagine produce direttamente cornici ed etichette, e da questa passata
unica viene il nome del più celebre, YOLO, *You Only Look Once* («si guarda una
volta sola»). A lungo sono stati meno precisi sui casi difficili, ma abbastanza
rapidi da lavorare in tempo reale su un video.

La minore precisione ha una ragione aritmetica. Il revisore in due tempi
esamina con calma soltanto le zone sospette, perché al primo passaggio ha già
scartato quasi tutto lo sfondo. Chi guarda una volta sola deve invece dare una
risposta per ogni casella dell'immagine, e le caselle che contengono un oggetto
sono una manciata, contro decine di migliaia di caselle di asfalto, di cielo e
di muro. Alla correzione arrivano quindi decine di migliaia di risposte quasi
tutte uguali e quasi tutte facili, e [sommate insieme, queste risposte
sommergono le poche difficili]{.pt-matita}: il rilevatore impara benissimo a
dire "niente", e molto peggio tutto il resto.

Abbassare in blocco il peso di tutte le risposte sulle caselle vuote, come si
faceva all'inizio, aiuta ma non basta. Fra le caselle vuote, infatti, migliaia
sono ovvie e qualcuna è insidiosa, e un peso unico le tratta tutte allo stesso
modo.

Il rimedio, trovato nel 2017, non tocca l'architettura ma cambia il modo di
correggere. Una risposta facile, cioè una risposta su cui il rilevatore ha già
ragione ed è anche sicuro, conta quasi zero, e a guidare l'apprendimento
restano i pochi casi su cui il rilevatore sbaglia ancora. Da allora lo
svantaggio in precisione si è in gran parte colmato, e fra le due famiglie è
rimasta soprattutto la differenza di velocità.

`````

`````{tab} Superiore

La famiglia a due stadi nasce con R-CNN {cite}`girshick2014rich`, che fa
passare nella rete, una alla volta, le circa duemila regioni proposte per ogni
immagine da un algoritmo esterno. Fast R-CNN {cite}`girshick2015fast` calcola
le feature map una volta sola sull'immagine intera, e da queste ritaglia
le regioni con un *RoI pooling*, che porta ciascuna regione a una dimensione
fissa. Faster R-CNN {cite}`ren2015faster`, infine, sostituisce le proposte
esterne con la *Region Proposal Network*, una rete che lavora sulle stesse
mappe.

In sintesi, il primo stadio propone le regioni candidate e il secondo le
classifica e ne raffina i riquadri, mentre le mappe dell'immagine si calcolano
una volta sola per tutti e due. L'accuratezza è elevata, ma la latenza è
maggiore, perché il secondo stadio elabora una regione alla volta.

[I due stadi aggirano per costruzione lo squilibrio fra oggetti e
sfondo]{.pt-matita}. Il primo stadio riduce le posizioni candidate da circa
centomila a uno o duemila, scartando quasi tutto lo sfondo; nel secondo si
campionano oggetti e sfondo in un rapporto fisso (uno a tre), oppure si
scelgono gli esempi più difficili {cite}`lin2017focal`.

La famiglia a uno stadio (YOLO {cite}`redmon2016you` e SSD {cite}`liu2016ssd`)
elimina invece la fase di proposta: una sola rete convoluzionale predice
simultaneamente riquadri e classi su una griglia dell'immagine. Il limite
storico di questa famiglia è stato lo squilibrio fra i pochi riquadri che
contengono un oggetto e i moltissimi riquadri di sfondo. La *focal loss* di
RetinaNet {cite}`lin2017focal` lo ha in gran parte risolto, e ha così
avvicinato le due famiglie in accuratezza. Detta $p$ la probabilità, stimata
dalla rete, che l'ancora contenga un oggetto della classe considerata, e posto
$p_t = p$ se l'ancora è positiva e $p_t = 1 - p$ se è sfondo, la cross-entropy
$-\log p_t$ diventa

$$
\mathrm{FL}(p_t) = -\alpha_t\,(1 - p_t)^{\gamma} \log p_t ,
$$

dove $\alpha_t$ vale $\alpha$ sulle ancore positive e $1 - \alpha$ sullo
sfondo: è un peso fisso per classe, come il $\lambda_{\text{noobj}}$ di YOLO.
La vera novità è invece il fattore $(1 - p_t)^{\gamma}$, perché dipende da
quanto l'esempio è già risolto, cioè da quanto la rete lo classifica bene.
Con $\gamma = 2$, in particolare, un esempio con $p_t = 0{,}9$ pesa cento volte
meno che nella cross-entropy, e uno con $p_t \approx 0{,}968$ pesa mille volte
meno.

Il lavoro usa $\gamma = 2$ e $\alpha = 0{,}25$, e quindi pesa gli oggetti un
terzo dello sfondo, al contrario di $\lambda_{\text{noobj}}$. La ragione è che,
una volta che il fattore focale ha reso trascurabili i negativi facili, sono i
positivi a richiedere meno enfasi. La somma, infine, si divide per il numero
delle sole ancore positive.

`````

## Le ancore: non partire da zero

Le due famiglie condividono un problema, e per anni hanno condiviso anche la
soluzione (che il primo YOLO non aveva ancora e che le versioni recenti hanno
tolto). Nello stesso punto dell'immagine possono trovarsi oggetti di forme
molto diverse: un pedone alto e stretto, un'auto bassa e larga, un pallone quasi
quadrato. Disegnare il riquadro giusto partendo dal nulla è quindi un compito
difficile per la rete. La soluzione si chiama **anchor box**, l’"ancora": un
riquadro di partenza già pronto, che la rete deve correggere invece di
inventarlo.

```{figure} ../figures/anchor-boxes.svg
:name: fig-anchor-boxes
:alt: Griglia sovrapposta a un'immagine con un pedone stilizzato; su un punto della griglia sono centrate tre ancore, una alta e stretta in terracotta che ricalca il pedone, una bassa e larga in teal e una quadrata in ocra, entrambe tratteggiate.
:width: 95%

In ogni punto della griglia la rete parte da più ancore di forma diversa: per
il pedone, quella alta e stretta (terracotta) è già quasi giusta.
```

`````{tab} Elementare

Un corniciaio non costruisce una cornice su misura per ogni quadro che entra in
bottega. Tiene pronti alcuni formati standard (verticale per i ritratti,
orizzontale per i paesaggi, quadrato) e ritocca quello che si avvicina di più
al quadro. Le ancore funzionano allo stesso modo.

In ogni punto dell'immagine la rete ha a disposizione alcune cornici
predefinite, di dimensioni e proporzioni diverse ({numref}`fig-anchor-boxes`).
Davanti a un pedone non deve inventare il rettangolo: prende la cornice
verticale, che ha già una forma simile, e la aggiusta. Correggere una cornice
quasi giusta è molto più facile che disegnarne una dal nulla, e per questo la
rete impara proprio queste piccole correzioni, insieme al nome di ciò che la
cornice contiene.

Le correzioni si esprimono in frazioni della cornice stessa, mai in
centimetri: "spostati a destra di un decimo della tua larghezza, allungati di
un quinto". Espressa così, la stessa istruzione va bene sia per la piccola
cornice del passerotto in fondo al prato sia per quella del camion in primo
piano. In centimetri non funzionerebbe: uno spostamento di tre centimetri
porterebbe la cornice del passerotto lontano dal passerotto e muoverebbe appena
quella del camion, per cui la rete dovrebbe imparare un ritocco diverso per ogni
dimensione di cornice.

Per imparare quale formato scegliere e di quanto ritoccarlo, il corniciaio ha
bisogno di quadri di prova di cui conosce già la cornice giusta: accosta la
propria a quella e, dalla differenza, impara come ritoccarla. Davanti a un
quadro nuovo, però, nessuno conosce la cornice giusta. Allora la rete ritocca
tutte le sue cornici, dice per ciascuna quanto è sicura che dentro ci sia
qualcosa, e alla fine tiene soltanto quelle di cui è più sicura.

`````

`````{tab} Superiore

Su ogni cella della feature map si centrano $k$ riquadri predefiniti, le
ancore, a più scale e proporzioni. [La rete non predice coordinate assolute:
per ciascuna ancora produce i punteggi di classe e quattro **offset**, che
deformano l'ancora verso il riquadro vero]{.pt-matita},

$$
t_x = \frac{x - x_a}{w_a}, \qquad
t_y = \frac{y - y_a}{h_a}, \qquad
t_w = \log\frac{w}{w_a}, \qquad
t_h = \log\frac{h}{h_a},
$$

dove $(x_a, y_a, w_a, h_a)$ sono il centro e le dimensioni dell'ancora e $(x,
y, w, h)$ quelli del riquadro da raggiungere. In addestramento, quando i
riquadri veri sono noti, ogni oggetto viene assegnato alle ancore che lo
ricoprono meglio, misurando la sovrapposizione con la IoU: le ancore che
ricoprono bene un oggetto diventano positive e imparano la classe e gli offset
necessari a raggiungerlo, mentre le altre fanno da sfondo.

In inferenza, invece, non c'è nessun riquadro vero da ricoprire. La rete
produce punteggi e offset per tutte le ancore, e ogni ancora deformata dai
propri offset diventa un riquadro candidato. La IoU ricompare soltanto alla
fine, calcolata fra i candidati stessi, per eliminare i doppioni sullo stesso
oggetto.

Su questo meccanismo si basano la *Region Proposal Network* di Faster R-CNN
{cite}`ren2015faster`, che usa $k=9$ ancore per posizione (3 scale × 3
proporzioni), e SSD {cite}`liu2016ssd`, che chiama le ancore *default boxes* e
le distribuisce su feature map a più risoluzioni, per coprire sia gli
oggetti piccoli sia quelli grandi. Esistono anche rilevatori *anchor-free*, che
predicono direttamente i centri e le distanze dai bordi, senza riquadri di
partenza. Le ancore restano comunque il modo più chiaro per capire come una
griglia fissa possa produrre riquadri di ogni forma.

`````

## Grandi e piccoli: le piramidi

Le ancore hanno dimensioni diverse, ma questo non basta. Per predire un
riquadro, infatti, la rete legge una *feature map*, cioè la griglia di numeri
con cui uno dei suoi strati descrive l'immagine, e una mappa sola non può
servire bene sia gli oggetti piccoli sia quelli grandi. Le mappe degli ultimi
strati descrivono che cosa c'è nell'immagine, ma hanno poca risoluzione, e un
oggetto piccolo vi occupa una cella o anche meno. Le mappe dei primi strati, al
contrario, conservano il dettaglio, ma non il significato.

La soluzione che si è imposta dal 2017 è la **piramide di feature** (*feature
pyramid*): le mappe dei vari strati, sempre più piccole, sono messe una sopra
l'altra come i piani di una piramide, e il significato calcolato negli ultimi
strati viene riportato fino ai primi.

`````{tab} Elementare

Nella bottega c'è un problema che le cornici non risolvono: nello stesso quadro
il passerotto in fondo al prato è una macchiolina di pochi puntini, mentre il
camion in primo piano occupa mezza tela. Per decidere le cornici, la rete
guarda il quadro attraverso una fila di aiutanti, ciascuno un passo più lontano
del precedente. Il primo sta a un palmo dalla tela e distingue ogni filo
d'erba, ma ne vede un pezzetto alla volta e non sa che cosa rappresenti.
L'ultimo, in fondo alla bottega, vede tutto il quadro e capisce che sul ramo
c'è un uccello, ma da così lontano non saprebbe dire dove l'uccello finisce.

La soluzione tradizionale consiste nel ripetere tutto più volte: si preparano
copie del quadro ingrandite e rimpicciolite, e si fa guardare ciascuna da capo.
Il metodo funziona, ma il lavoro cresce con la superficie di tutte le copie
messe insieme, e una copia ingrandita al doppio ha una superficie quattro volte
più grande.

La piramide di feature richiede molto meno lavoro, perché la fila guarda il
quadro una volta sola: chi sta più indietro non lo riguarda da capo, ma lavora
sugli appunti già riassunti dall'aiutante che gli sta davanti.

A questo punto il significato torna indietro lungo la fila. L'ultimo aiutante
segna a grandi linee su un foglio di carta lucida «qui c'è un uccello»;
l'aiutante davanti a lui ingrandisce il foglio fino alla misura dei propri
appunti, lo posa sopra di essi e lo ripassa con il suo tratto più fine, e così
via fino al primo. [Alla fine ognuno ha le due cose insieme: il dettaglio del
proprio sguardo e il significato portato da chi vedeva l'insieme]{.pt-matita}.
Tutti, poi, decidono le cornici seguendo lo stesso manuale, che sa leggere un
solo formato di foglio: per questo ognuno ricopia i propri appunti su quel
formato.

Ciascun oggetto è affidato all'aiutante che lo vede alla misura giusta, e che
usa le cornici adatte a quella misura: il passerotto a chi sta vicino alla
tela, il camion a chi sta in fondo. Resta un limite: nessuno trova un
passerotto di due o tre puntini. Per ragioni di spazio nemmeno il primo
aiutante si avvicina più di un palmo, e non vede dettagli più fini di così;
inoltre, per un passerotto tanto piccolo, anche la cornice più piccola della
bottega è troppo larga.

`````

`````{tab} Superiore

Le reti convoluzionali hanno già una struttura piramidale. In una ResNet, ad
esempio, l'uscita $\mathbf{C}_l$ dell'ultimo blocco dello stadio $l$ ha passo
$2^l$ rispetto all'ingresso, cioè $4, 8, 16, 32$ pixel per $l = 2, \dots, 5$,
e un numero di canali sempre maggiore: salendo di stadio la risoluzione
diminuisce e la semantica aumenta.

Le architetture precedenti imponevano un compromesso. Faster R-CNN legge da
una mappa sola ($\mathbf{C}_4$ con una ResNet, passo $16$), in cui un oggetto
di $32$ pixel occupa due celle per lato. La piramide d'immagine, d'altra parte,
esegue la rete su più versioni ridimensionate dell'immagine: il costo è
$\sum_i s_i^2$ volte quello di un passaggio solo (con le scale $\tfrac12$, $1$
e $2$ vale $5{,}25$), e l'addestramento su tutte le scale esaurisce la memoria
disponibile. Per questo la si usa soltanto in inferenza, in modo incoerente con
l'addestramento. SSD predice da mappe a più profondità ma, per non usare quelle
semanticamente troppo deboli, parte da strati già alti, e rinuncia così alle
mappe più fini, che sono quelle che servono agli oggetti piccoli.

La **Feature Pyramid Network** {cite}`lin2017feature` costruisce invece un
percorso dall'alto in basso con connessioni laterali, e predice da ogni
livello:

$$
\mathbf{M}_5 = \mathrm{conv}^{(5)}_{1\times1}(\mathbf{C}_5), \qquad
\mathbf{M}_l = \mathrm{conv}^{(l)}_{1\times1}(\mathbf{C}_l)
+ \mathrm{up}_2(\mathbf{M}_{l+1}), \qquad
\mathbf{P}_l = \mathrm{conv}^{(l)}_{3\times3}(\mathbf{M}_l),
$$

dove la seconda relazione vale per $l = 4, 3, 2$ e la terza per tutti i
livelli. Ogni convoluzione laterale $\mathrm{conv}^{(l)}_{1\times1}$ ha pesi
propri, perché i $\mathbf{C}_l$ hanno numeri di canali diversi, e porta tutti i
livelli a $d = 256$ canali; nessuna di queste convoluzioni è seguita da
un'attivazione. L'operatore $\mathrm{up}_2$ è il sovracampionamento di fattore
due al vicino più prossimo, e la sua uscita combacia con $\mathbf{C}_l$ quando
il lato dell'ingresso è multiplo di $32$ (le implementazioni riempiono
l'immagine fino a renderlo tale). La convoluzione $3\times3$, infine, attenua i
blocchi $2\times2$ lasciati da quel sovracampionamento.

[Ogni $\mathbf{P}_l$ ha così la risoluzione di $\mathbf{C}_l$ e la semantica
che scende da $\mathbf{C}_5$]{.pt-matita}, a un costo molto inferiore a quello
di una piramide d'immagine, e concentrato sul livello più fine. Le teste di
predizione sono condivise fra i livelli, come in una piramide d'immagine, e per
questo tutti i livelli vanno portati alla stessa $d$. Anche FCN e U-Net, reti
per la segmentazione, hanno un percorso dall'alto in basso; la novità della
FPN rispetto a queste reti sta proprio nel predire da ogni livello con le
stesse teste.

Nella RPN le ancore di ciascun livello hanno una sola area,
$32^2, 64^2, 128^2, 256^2, 512^2$ pixel su $\mathbf{P}_2, \dots, \mathbf{P}_6$,
in tre proporzioni: ci sono quindi tre ancore per posizione su ciascun livello,
e quindici forme distinte su tutta la piramide. Il livello $\mathbf{P}_6$
sottocampiona $\mathbf{P}_5$ con passo $2$, e serve soltanto alla RPN. Nel
secondo stadio, una regione di lati $w$ e $h$, misurati sull'immagine che entra
nella rete, si legge dal livello

$$
l = \left\lfloor l_0 + \log_2\!\left(\sqrt{wh}\,/\,224\right)\right\rfloor,
\qquad l_0 = 4,
$$

troncato a $l \in \{2, \dots, 5\}$. Il $\log_2$ viene dal passo $2^l$, e
$l_0 = 4$ riproduce il Faster R-CNN che legge da $\mathbf{C}_4$. Una regione
con $\sqrt{wh}$ fra $224$ (il lato canonico delle immagini nel pre-addestramento
su ImageNet) e $448$ va su $\mathbf{P}_4$, e ogni dimezzamento di $\sqrt{wh}$
fa scendere di un livello. Ne segue che, sul proprio livello, una regione con
$\sqrt{wh}$ fra $56$ e $896$ copre fra $14$ e $28$ celle per lato; sotto i
$56$ pixel la troncatura a $\mathbf{P}_2$ ne lascia meno.

Il limite sugli oggetti piccoli è doppio. Da un lato $\mathbf{P}_2$ ha passo
$4$, perché la $\mathbf{C}_1$ è esclusa per ragioni di memoria; dall'altro
l'ancora più piccola è $32^2$, e un oggetto di $10 \times 10$ pixel ha con
qualunque ancora una IoU al massimo di $0{,}098$, molto sotto la soglia. Un
oggetto così diventa positivo, quindi, soltanto grazie alla regola che assegna
a ogni oggetto vero la sua ancora migliore.

`````

## Quanto è buona una predizione? IoU e mAP

Un riquadro predetto non si sovrappone mai perfettamente a quello vero. Per
misurare la sovrapposizione si usa la grandezza già incontrata fra i compiti
della visione, l’**Intersection over Union** (IoU), cioè l'area in comune
divisa per l'area coperta in tutto. Nel rilevamento, però, la IoU serve anche a
qualcosa di più: è il punto di partenza per valutare un rilevatore nel suo
complesso.

```{figure} ../figures/iou.svg
:name: fig-iou
:alt: Due riquadri sovrapposti, reale in teal e predetto in terracotta; a sinistra evidenziata in ocra l'area di intersezione, a destra in tinta teal l'area di unione.
:width: 90%

L'Intersection over Union confronta il riquadro predetto (terracotta) con quello
reale (teal): è l'area di intersezione divisa per l'area di unione.
```

`````{tab} Elementare

Chi corregge appoggia sulla foto del cane un foglio trasparente con la cornice
giusta, e lo confronta con la cornice tracciata dal rilevatore
({numref}`fig-iou`). Le cornici non combaciano mai perfettamente.

La foto è stampata su carta a quadretti, e quindi la somiglianza fra le
cornici si misura contando i quadretti: quelli coperti da tutte e due le
cornici, divisi per quelli coperti da almeno una. Se i quadretti in comune sono
trenta e quelli coperti in tutto sono sessanta, la misura vale
$30/60 = 0{,}5$. Questa misura si chiama IoU e dà sempre un numero fra 0 e 1:
vale 1 quando le cornici si sovrappongono quadretto per quadretto, e 0 quando
non si toccano nemmeno.

Il correttore deve poi stabilire da quale valore una cornice si considera
buona. La regola abituale è la metà: da 0,5 in su la cornice è accettata.
Quella metà, però, è una scelta convenzionale, e spostarla cambia i verdetti.
Se la si porta a 0,7 o a 0,9, la classifica fra due rilevatori può ribaltarsi,
perché il voto di quello che indovina sempre il nome ma disegna cornici
approssimative scende molto più in fretta del voto di quello che le disegna
precise.

Supponiamo che in una foto ci siano tre cani, e che il rilevatore consegni
cinque cornici, ordinate dalla più sicura alla meno sicura. Il correttore le
esamina in quest'ordine. Una cornice è giusta se copre abbastanza un cane che
nessuna cornice precedente ha già preso per sé, e da quel momento quel cane le
appartiene. Una seconda cornice sullo stesso animale, quindi, per quanto ben
piazzata, finisce fra gli errori. Dopo ogni cornice giusta il correttore si
ferma e conta quante cornici giuste ha trovato su quante ne ha esaminate:
questa frazione è la precisione.

Diciamo che siano giuste la prima cornice e le ultime due. Le fermate sono
allora tre, e la precisione vale prima 1 su 1, cioè 1; poi 2 su 4, cioè 0,50;
infine 3 su 5, cioè 0,60. I tre numeri oscillano, perché ogni cornice
sbagliata abbassa la precisione e la giusta che viene dopo la rialza: salgono e
scendono come i denti di una sega.

Prima di sommare questi numeri, il correttore li appiattisce: al posto del
valore di ciascuna fermata prende il più alto fra quel valore e tutti quelli
delle fermate successive. I tre numeri diventano così 1, 0,60 e 0,60. Ciascuno
è la precisione migliore che il correttore troverebbe se accettasse di andare
un po’ più avanti nella fila, fino a una delle cornici giuste successive.

L'appiattimento rende anche il voto più stabile. Se due cornici quasi
ugualmente sicure si scambiano di posto, i denti della sega si spostano, mentre
il valore più alto fra la fermata attuale e quelle successive spesso resta lo
stesso. Spesso, ma non sempre: se si scambiassero le prime due cornici, la
prima fermata cadrebbe a 1 su 2, e dopo l'appiattimento varrebbe 0,60 invece
di 1.

Tornando all'esempio, la somma dei valori appiattiti è 2,20, e si divide per
tre, cioè per il numero dei cani presenti nella foto e non per le cinque
cornici disegnate: il risultato è 0,73. [Un cane che nessuna cornice avesse
cerchiato non aggiungerebbe niente alla somma, e resterebbe comunque nel
divisore]{.pt-matita}. Per questo un rilevatore che disegna una cornice sola,
la più sicura di tutte, ha una precisione altissima ma ottiene un voto basso;
uno che ne disegna mille cerchia tutti e tre i cani, ma a ogni fermata sconta
gli errori che ha accumulato prima.

Questo 0,73 è il voto sulla categoria dei cani, e si chiama **Average
Precision** (AP), cioè precisione media: è già una media, calcolata sui cani
veri. Non tutti i correttori, però, si fermano nei punti in cui si ferma il
nostro: alcuni guardano la fila in undici punti fissati in anticipo, altri in
centouno, e due voti calcolati con regole diverse non si possono confrontare.

Il correttore ripete poi lo stesso calcolo sulle auto, sui semafori, sulle
biciclette, e fa la media dei voti delle varie categorie: è la «m» di *mean*
della **mAP**, la media delle AP. Il risultato è un numero fra 0 e 1, e più è
alto, più spesso il rilevatore indovina insieme la cornice e il nome. Nelle
competizioni più rigorose il correttore ripete l'intero calcolo con dieci
soglie, da 0,5 a 0,95, e fa la media delle dieci mAP, così che nessun
rilevatore possa farsi valutare con la soglia che gli conviene di più.

`````

`````{tab} Superiore

Dati il riquadro predetto $A$ e quello reale $B$, la IoU è

$$
\text{IoU} = \frac{|A \cap B|}{|A \cup B|} \in [0,1] .
$$

Fissata una soglia (ad esempio $\text{IoU} \ge 0{,}5$), le predizioni si
esaminano in ordine di confidenza decrescente. Una predizione è un vero
positivo se supera la soglia con un oggetto reale non ancora assegnato, e in
quel caso l'oggetto viene «consumato». [Ogni oggetto reale si accoppia quindi
a una sola predizione, e i duplicati, per quanto ben sovrapposti, contano come
falsi positivi]{.pt-matita}.

Da questi abbinamenti si costruisce, per ciascuna classe, la curva
*precision–recall*. L’**Average Precision** (AP) è l'area sotto la versione
interpolata di questa curva, cioè sotto il suo inviluppo monotono decrescente,
campionato a 11 punti di recall nel VOC fino al 2009, a tutti i cambi di recall
dal 2010, e a 101 punti in COCO.

La curva grezza ha un andamento a denti di sega, e lo scambio di posto fra due
predizioni di confidenza quasi uguale ne sposta i denti. L'inviluppo, che a
ogni valore di recall prende la precisione migliore ottenibile a recall uguale
o maggiore, attenua questo effetto {cite}`everingham2010pascal`: uno scambio
che non tocca quel massimo non cambia nulla, mentre uno scambio che lo tocca
sposta comunque l'AP. Le convenzioni di campionamento, però, restano diverse,
e un AP calcolato a 11 punti non è confrontabile con uno calcolato a 101.

La **mean Average Precision** (mAP) è la media dell'AP sulle classi. Il
benchmark COCO rende la metrica più severa mediando la mAP su dieci soglie di
IoU, da $0{,}5$ a $0{,}95$ a passi di $0{,}05$: in questo modo premia i
modelli che localizzano con precisione, e non soltanto quelli che indovinano la
classe.

Per la stessa ragione, quando si usa una soglia sola, la sua scelta influisce
sulla classifica. Se la soglia si alza, una predizione che indovina la classe
con un riquadro approssimativo, accettata a $0{,}5$, diventa un falso positivo
e lascia il suo oggetto senza abbinamento. Un rilevatore che produce riquadri
di questo tipo perde AP più in fretta di uno che localizza con precisione, e i
due rilevatori possono scambiarsi di posto in classifica, con il primo avanti
in $\text{AP}_{50}$ e il secondo in $\text{AP}_{75}$ (l'AP alle soglie
$0{,}5$ e $0{,}75$).

`````

Le predizioni che arrivano a questa valutazione, però, sono già state
ripulite. La rete, infatti, non produce un riquadro per ogni oggetto, ma
migliaia di riquadri: in ogni punto della griglia tiene pronte le sue ancore, e
i punti della griglia sono a loro volta migliaia. Di conseguenza, attorno a
ogni oggetto si accumulano decine di riquadri quasi identici, ciascuno con la
sua **confidenza**, cioè il numero fra 0 e 1 con cui la rete dichiara quanto è
sicura che dentro il riquadro ci sia un oggetto.

La **non-maximum suppression** (alla lettera «soppressione di ciò che non è il
massimo», in genere abbreviata in NMS) sfoltisce questi riquadri con una regola
semplice, applicata a una classe alla volta. Si ordinano i riquadri per
confidenza, si tiene il più sicuro e si scartano tutti quelli che gli si
sovrappongono oltre una soglia di IoU fissata in partenza, di solito fra 0,3 e
0,7; poi si ripete la stessa operazione sui riquadri rimasti, finché non resta
più niente da esaminare. Poiché ogni riquadro tenuto si confronta con tutti
quelli rimasti, nel caso peggiore il lavoro cresce con il quadrato del numero
di riquadri.

La NMS è il passo finale di quasi tutti i rilevatori delle due famiglie, anche
se negli schemi non compare quasi mai. Senza di essa ogni oggetto arriverebbe
alla valutazione con un grappolo di doppioni, e tutti tranne uno conterebbero
come errori.

Il punto debole della NMS sono le scene affollate. Due persone vere, una un po’
dietro l'altra, hanno riquadri molto sovrapposti, e la regola elimina il
riquadro meno sicuro come se fosse un doppione. La **Soft-NMS** invece non
scarta i riquadri sovrapposti, ma ne abbassa la confidenza, tanto più quanto
più si sovrappongono: in questo modo una persona vera parzialmente coperta ha
ancora una possibilità di essere trovata {cite}`bodla2017softnms`.

Esiste però una terza via, in cui i doppioni non si presentano affatto. Una
famiglia di rilevatori inaugurata nel 2020 da DETR {cite}`carion2020end` (sigla
di *detection transformer*) chiede alla rete un numero fisso di risposte, ad
esempio cento. Durante l'addestramento le risposte si abbinano agli oggetti
veri una a una, come si assegnano i posti a tavola: ogni oggetto vero riceve
una sola risposta, nessuna risposta serve due oggetti, e fra tutte le
assegnazioni possibili si sceglie quella che nel complesso commette meno
errori.

Il costo di ogni coppia, formata da una risposta e da un oggetto vero, è tanto
più basso quanto più alta è la probabilità che la risposta assegna alla classe
giusta, e tanto più alto quanto più distanti sono i due riquadri. Il problema
prende il nome di **abbinamento bipartito** (*bipartite matching*), e
l’*algoritmo ungherese* lo risolve senza provare tutte le combinazioni, con un
lavoro che cresce come il cubo del numero di risposte. Gli oggetti veri si
completano con «nessun oggetto» fino a cento, e tutte le risposte rimaste
vengono premiate quando dicono «qui non c'è niente».

L'addestramento, quindi, punisce i doppioni invece di eliminarli dopo, e alla
fine la rete smette di produrne. Senza doppioni la NMS non serve più, e DETR
fa a meno anche delle ancore.

Lo svantaggio è stato un addestramento molto più lungo, e risultati peggiori
sugli oggetti piccoli. DETR si addestra per 500 epoche, contro le 109 di Faster
R-CNN, il rilevatore a due stadi di riferimento, nella versione che l'articolo
di DETR riaddestra per un confronto alla pari; la versione standard di Faster
R-CNN ne usa 36.

## La famiglia YOLO: ancore e NMS tolte una alla volta

Dieci anni di storia del rilevamento si possono ripercorrere seguendo una
famiglia sola. Il primo YOLO {cite}`redmon2016you` aveva soltanto la griglia:
niente ancore, una passata sola, riquadri grossolani, e oggetti piccoli persi
quando si affollavano nella stessa cella. Le versioni successive adottano, uno
dopo l'altro, gli accorgimenti comuni agli altri rilevatori.

YOLOv2 {cite}`redmon2017yolo9000` introduce le ancore e, invece di definirle a
mano, le ricava dai dati: raggruppa i riquadri veri del dataset per trovare le
forme che ricorrono più spesso. YOLOv3 {cite}`redmon2018yolov3` predice su tre
griglie a risoluzione diversa, in modo che anche un oggetto piccolo trovi una
griglia abbastanza fitta da vederlo. Al posto della softmax, inoltre, usa tanti
classificatori indipendenti, uno per classe, perché la stessa figura può essere
insieme «persona» e «pedone».

Poi la famiglia si divide, ma [il filo conduttore resta uno: ha adottato e poi
abbandonato le ancore, e ha fatto a meno anche della NMS, che usava fin dal
primo modello]{.pt-matita}. Dal 2020 due linee parallele portano questo nome.
Da una parte ci sono gli articoli di gruppi di ricerca (YOLOv4 nel 2020 e
YOLOv7 nel 2022, degli stessi autori, e YOLOv10 nel 2024); dall'altra c'è il
software della società Ultralytics {cite}`jocher2026ultralytics`, la cui
storia si ricostruisce soprattutto dai registri delle versioni. YOLOv5, ad
esempio, è una libreria PyTorch su cui non è mai stato pubblicato un articolo
scientifico.

YOLOv8, nel 2023, toglie le ancore e predice direttamente il centro e le
distanze dai bordi, come i rilevatori detti *anchor-free*. Anche della NMS si
può fare a meno: lo fa, ad esempio, YOLO26, uscito all'inizio del 2026
{cite}`jocher2026yolo26`. Questo modello punisce i doppioni durante
l'addestramento, con la stessa idea dell'abbinamento uno a uno di DETR (un'idea
entrata nella famiglia con YOLOv10, un lavoro dell'Università Tsinghua), e
quindi l'uscita della rete è già il risultato finale. Del primo YOLO restano
così la griglia, la passata unica e il nome.

Per provare un rilevatore della famiglia bastano sei righe di codice. La
libreria si installa con `pip install ultralytics`, scarica i pesi alla prima
esecuzione e contiene una foto di prova: un minibus elettrico e, sul
marciapiede, quattro figure, due intere e due tagliate dai bordi della foto.

```{code-block} python
:class: pt-lento

# pip install ultralytics; alla prima esecuzione scarica 5 MB di pesi.
from ultralytics import YOLO, ASSETS

modello = YOLO("yolo26n.pt")            # "n" come nano, la taglia più piccola
[esito] = modello(ASSETS / "bus.jpg", nms=False, verbose=False)
for riquadro in esito.boxes:
    nome = esito.names[int(riquadro.cls)]
    print(f"{nome:10s} confidenza {float(riquadro.conf):.2f}")
```

```text
bus        confidenza 0.92
person     confidenza 0.91
person     confidenza 0.91
person     confidenza 0.87
person     confidenza 0.53
```

Il rilevatore trova cinque oggetti, e nessuna NMS è intervenuta sui riquadri,
perché l'opzione `nms=False` sceglie l'uscita addestrata a non produrre
doppioni. Accanto a questa, che è già il risultato finale, YOLO26 conserva
un'uscita tradizionale, che propone molti riquadri per ogni oggetto e ha ancora
bisogno della NMS. Senza l'opzione la libreria usa l'una o l'altra, a seconda
della versione, e con l'uscita tradizionale le confidenze sono diverse.

Le due persone intere hanno confidenza 0,91; quella di schiena sul bordo destro
0,87; la confidenza 0,53 appartiene alla figura di cui la foto mostra soltanto
una spalla, sul bordo sinistro, e per questa mezza persona la rete risponde con
un mezzo sì. I pesi stanno sul server di chi pubblica il modello, e la libreria
si aggiorna spesso: con pesi nuovi, o con una versione nuova della libreria, le
cifre esatte possono cambiare, ma la lettura resta la stessa, con la confidenza
che cala dove calerebbe anche la nostra.

## Segmentare: dal riquadro alla sagoma

Il riquadro è comodo ma grossolano: il rettangolo attorno a un pedone contiene
sempre molto sfondo. Quando serve il contorno preciso, pixel per pixel, si
passa alla segmentazione, che ha due varianti da tenere distinte.

Prima di descriverle, consideriamo la forma che molte reti di segmentazione
hanno in comune: un ramo che riassume l'immagine e un ramo che la ricostruisce.
La rete più nota con questa forma è la **U-Net** {cite}`ronneberger2015u`, il
cui schema disegna una U. La forma serve perché la segmentazione ha due
esigenze opposte: per capire *che cosa* c'è in una zona bisogna allontanarsi
dai pixel e osservare un'area ampia, mentre per disegnarne il contorno preciso
bisogna restare vicini ai pixel.

Nel ramo che scende, la rete rimpicciolisce l'immagine e capisce sempre meglio
che cosa contiene; nel ramo che risale, torna alla risoluzione di partenza per
dire dove si trova ogni cosa, e a ogni gradino della risalita riceve
l'informazione raccolta allo stesso gradino durante la discesa. Questo
passaggio avviene lungo le connessioni orizzontali dello schema, dette **skip
connection**, senza le quali il contorno ricostruito sarebbe sfocato.

```{figure} ../figures/u-net-clessidra-con-skip.svg
:name: fig-unet
:alt: "Schema a forma di U: il braccio discendente di sinistra riduce progressivamente la risoluzione, dall'immagine intera a metà a un quarto; in fondo c'è il collo di bottiglia; il braccio ascendente di destra la recupera per gradi fino alla mappa a piena risoluzione. Fra livelli corrispondenti dei due bracci corrono connessioni orizzontali tratteggiate, le skip connection, che copiano e concatenano."
:width: 88%

La clessidra della U-Net. Scendendo si capisce *cosa* c'è nell'immagine e si
perde *dove*; le connessioni orizzontali riportano il «dove» dal ramo di
discesa a quello di risalita.
```

In {numref}`fig-unet` le skip connection sono le linee tratteggiate. [La rete
svolge i due compiti incompatibili su due rami distinti, e a ogni livello li
ricollega]{.pt-matita}.

`````{tab} Elementare

La **segmentazione semantica** colora ogni pixel dell'immagine secondo la sua
categoria: tutti i pixel di "strada" di un colore, quelli di "cielo" di un
altro, quelli di "persona" di un terzo. Non distingue però i singoli
individui, e due pedoni vicini diventano un'unica macchia "persona".

La **segmentazione di istanza** fa un passo in più, e separa anche gli
individui: pedone-1 e pedone-2 ricevono maschere distinte. È come colorare un
disegno restando dentro le linee, ma dando a ogni personaggio una tinta
propria.

Il modo più diffuso di ottenerla riusa il rilevatore. Prima si cerchia ogni
pedone con la sua cornice, come nel rilevamento; poi, dentro ogni cornice e
soltanto lì, si decide pixel per pixel che cosa appartiene al pedone e che cosa
al marciapiede rimasto dentro il rettangolo. Le cornici tengono separati gli
individui e la colorazione rifinisce la sagoma; poiché ogni cornice arriva già
con il suo nome, per ciascun pedone si ottengono insieme la cornice, il nome e
il contorno.

`````

`````{tab} Superiore

La **segmentazione semantica** assegna una classe a ogni pixel. La svolta è la
*Fully Convolutional Network* {cite}`long2015fully`, che sostituisce gli strati
densi finali con convoluzioni e *upsampling*, e produce così una mappa di
classi a piena risoluzione. L'articolo introduce già le *skip connection*: la
sezione «Combining what and where» fonde la predizione grossolana con gli
strati a stride più fine, e le varianti FCN-16s e FCN-8s si distinguono dal
modello base soltanto per il numero di skip. U-Net {cite}`ronneberger2015u`,
dello stesso anno e nata per l'imaging biomedico, ne generalizza la forma con
un decoder simmetrico, che a ogni livello concatena l'intera feature map
dell'encoder invece di sommare due mappe di punteggi di classe a due soli
livelli.

La **segmentazione di istanza** unisce il rilevamento e le maschere.
**Mask R-CNN** {cite}`he2017mask` estende Faster R-CNN con un terzo ramo che,
per ciascuna regione, predice una maschera binaria $28 \times 28$ per ogni
classe, con una sigmoide per pixel invece di una softmax fra le classi.
Soltanto la maschera della classe vera riceve il gradiente, e per questo le
classi non competono fra loro pixel per pixel.

Le feature della regione, inoltre, si estraggono con **RoIAlign**, che campiona
la mappa per interpolazione bilineare invece di arrotondare alla griglia le
coordinate della regione, perché l'arrotondamento sposterebbe la maschera di
frazioni di cella. Mask R-CNN ottiene così, insieme, il riquadro, la classe e
la sagoma di ogni singola istanza. Come base usa una ResNet (o una ResNeXt)
con la piramide di feature, che negli esperimenti dell'articolo supera la
lettura dalla sola $\mathbf{C}_4$ sia in accuratezza sia in velocità.

Consideriamo infine le metriche. Per la segmentazione semantica la IoU si
calcola per classe, sui pixel di tutto il dataset,
$\mathrm{IoU}_k = \mathrm{TP}_k /
(\mathrm{TP}_k + \mathrm{FP}_k + \mathrm{FN}_k)$,
e la **mIoU** è la media di questi valori sulle $K$ classi. In ambito medico
si preferisce il coefficiente di **Dice**,

$$
\mathrm{Dice}(A, B) = \frac{2\,|A \cap B|}{|A| + |B|}
= \frac{2\,\mathrm{IoU}}{1 + \mathrm{IoU}},
$$

che coincide con la F1 calcolata sui pixel. Maschera per maschera, il Dice
ordina le predizioni come la IoU, mentre le medie possono invertire l'ordine.
La sua versione continua, con le probabilità al posto delle maschere binarie,
si usa anche come loss, perché non si lascia sommergere dai moltissimi pixel di
sfondo quando la lesione occupa pochi pixel. Per la segmentazione di istanza si
usa di nuovo la mAP, con la IoU fra maschere al posto della IoU fra riquadri.

`````

Le due varianti si possono anche unire in un compito solo, la **segmentazione
panottica** {cite}`kirillov2019panoptic`. Ogni pixel riceve una categoria, come
nella segmentazione semantica; i pixel degli oggetti che si possono contare (i
pedoni, le automobili) ricevono in più il numero dell'individuo a cui
appartengono, come nella segmentazione di istanza, mentre i pixel delle regioni
che non si contano (la strada, il cielo) restano una macchia unica. In inglese
i due tipi si chiamano *things* e *stuff*. La misura che li valuta insieme, la
*panoptic quality*, riassume in un numero solo quanto sono corrette le sagome e
quanti individui sono stati trovati.

## Risalire di risoluzione: la convoluzione trasposta

Nelle reti di segmentazione c'è un passaggio rimasto in ombra. Le convoluzioni
e il pooling (l'operazione che riassume ogni piccolo blocco della griglia in un
numero solo) *riducono* le mappe, cioè le griglie di numeri che ogni strato
consegna al successivo. Alla fine del ramo discendente della U, quello che
comprime, un'immagine di 512×512 pixel può essersi ristretta, ad esempio, a
16×16. Questo ramo si chiama encoder («la parte che riassume»), come nella
{doc}`sezione sull'apprendimento senza
etichette </VisioneArtificiale/senza-etichette>`, dove l'encoder riassumeva
un'immagine in una lista di numeri; qui, invece, il riassunto è una griglia
piccola.

L'uscita della segmentazione, però, va data pixel per pixel, alla risoluzione
di partenza. Serve quindi una seconda metà della rete che riespanda la
griglia: questa parte prende il nome di **decoder**. Per risalire di
risoluzione, l'operazione che la *Fully Convolutional Network*
{cite}`long2015fully` ha reso standard è la **convoluzione trasposta**
(*transposed convolution*), cioè una convoluzione che, invece di rimpicciolire
la mappa, la ingrandisce, usando numeri che la rete impara.

```{figure} ../figures/convoluzione-trasposta.svg
:name: fig-convoluzione-trasposta
:alt: Una mappa due per due con i valori 1, 2, 3 e 4, ciascuno in un colore della palette, viene espansa da un kernel due per due con stride 2 in una mappa quattro per quattro in cui ogni valore diventa un blocco due per due dello stesso colore.
:width: 95%

Convoluzione trasposta con un kernel $2 \times 2$ di tutti 1, applicato ogni
due caselle: ogni valore della mappa piccola "timbra" un blocco
$2 \times 2$ della mappa grande.
```

`````{tab} Elementare

Prendi una mappa piccola, $2 \times 2$, con quattro numeri:

$$
\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}
$$

e un timbro, anch'esso $2 \times 2$, con il disegno più semplice possibile:
tutti 1. La convoluzione trasposta funziona come una timbratura: ogni numero
della mappa piccola dà un colpo di timbro su una tela più grande, e il suo
valore regola la forza della pressione. Lo spostamento del timbro fra un colpo
e l'altro si sceglie in anticipo, e si chiama passo (*stride*). Con passo 2,
cioè spostando il timbro di due caselle ogni volta, i quattro colpi cadono uno
accanto all'altro senza sovrapporsi, e la tela diventa $4 \times 4$
({numref}`fig-convoluzione-trasposta`):

$$
\begin{pmatrix}
1 & 1 & 2 & 2 \\
1 & 1 & 2 & 2 \\
3 & 3 & 4 & 4 \\
3 & 3 & 4 & 4
\end{pmatrix}
$$

L'1 ha stampato un blocchetto di 1, il 4 un blocchetto di 4. Con passo 1,
invece, i colpi si sarebbero sovrapposti, e nelle caselle condivise i valori si
sarebbero sommati. Anche in quel caso, però, con un timbro di due caselle ogni
casella interna riceve lo stesso numero di colpi, e soltanto le caselle del
bordo ne ricevono meno.

Un difetto compare invece quando il timbro non copre un numero intero di passi,
ad esempio quando un timbro di tre caselle si sposta ogni volta di due. In
questo caso le caselle si alternano, una riceve due colpi e la vicina uno solo,
e nell'immagine finale compare una trama regolare a quadretti che nella scena
non c'era.

C'è poi un'informazione che la timbratura non può conoscere. La mappa
$2 \times 2$ di partenza viene dalla discesa, che aveva riassunto una tela più
grande prendendone le caselle a due a due. Una tela di quattro caselle di lato
e una di cinque, però, si riducono tutte e due alla stessa mappa, perché la
discesa non sa che fare della quinta casella, rimasta spaiata, e la lascia
fuori.

Il riassunto non ricorda da quale delle due tele veniva, e la timbratura
risale sempre alla più piccola. Per questo chi accoppia una discesa e una
risalita si ritrova ogni tanto con le due metà della clessidra sfalsate di una
casella, e deve indicare a mano quale delle due dimensioni voleva ottenere.

Con questo timbro, il più semplice possibile, abbiamo soltanto ingrandito la
mappa. In generale, però, i numeri sul timbro non sono fissi: la rete li impara,
e può scoprire timbri che sfumano i bordi e ricostruiscono i dettagli molto
meglio di un semplice ingrandimento. Può anche fare il contrario, e imparare
timbri che disegnano comunque la trama a quadretti, anche quando i colpi cadono
ordinati e ogni casella ne riceve lo stesso numero.

[Scegliere bene il passo, quindi, non basta a evitare la trama]{.pt-matita}, e
molte reti recenti preferiscono una strada più prudente: ingrandiscono la mappa
in modo fisso, ricopiando ogni casella o sfumando fra una casella e la vicina,
e poi vi applicano una convoluzione ordinaria, di quelle che non ingrandiscono.

`````

`````{tab} Superiore

La dimensione dell'uscita è data da una formula chiusa:

$$
o = s\,(i - 1) + k - 2p ,
$$

dove $i$ è il lato della mappa in ingresso, $k$ quello del kernel, $s$ lo
stride e $p$ il padding. Nell'esempio della figura $i=2$, $k=2$, $s=2$, $p=0$,
quindi $o = 2 \cdot 1 + 2 - 0 = 4$. La formula assume dilatazione 1 e
`output_padding` nullo. Il parametro `output_padding` esiste perché la
convoluzione diretta porta ingressi di dimensioni diverse nella stessa uscita
(con $k=3$, $s=2$, $p=1$ sia un $7$ sia un $8$ diventano $4$): la risalita,
quindi, non è univoca, e la formula restituisce soltanto la più piccola delle
dimensioni di partenza possibili. Chi applica la formula a una U-Net reale e
trova le mappe dei due rami disallineate di un pixel sta osservando proprio
questo effetto.

Il nome viene dall'algebra lineare. Se si srotola l'ingresso in un vettore, una
convoluzione è la moltiplicazione per una matrice sparsa $\mathbf{C}$, e la
convoluzione trasposta moltiplica per $\mathbf{C}^\top$, che riporta il vettore
alla dimensione di partenza. È la stessa operazione con cui la backpropagation
propaga il gradiente attraverso uno strato convoluzionale: in altri termini, il
*forward* della trasposta è il *backward* della convoluzione. Il vecchio nome
"deconvoluzione" è quindi fuorviante: l'operazione non inverte la
convoluzione, ne inverte soltanto la geometria. In PyTorch corrisponde a
`nn.ConvTranspose2d`.

Quando $k$ non è multiplo di $s$, le applicazioni del kernel si sovrappongono
in modo disomogeneo, e l'uscita mostra i tipici **artefatti a scacchiera**
{cite}`odena2016deconvolution`. Se ne potrebbe concludere che basti scegliere
$k$ multiplo di $s$, ma l'articolo citato mostra il contrario: [questa scelta
elimina la disomogeneità geometrica, ma non gli artefatti]{.pt-matita}, perché
una rete impara facilmente kernel che li producono anche quando la
sovrapposizione è uniforme. Per questa ragione, e non soltanto per la
divisibilità, molte architetture recenti preferiscono un upsampling fisso
(bilineare o *nearest-neighbor*) seguito da una convoluzione ordinaria.

`````

## Dove serve davvero

Nella guida autonoma, il rilevamento e la segmentazione insieme indicano al
veicolo dove si trovano i pedoni e dove finisce la carreggiata. Nell’imaging
medico, la U-Net e le reti derivate delimitano un nodulo (un piccolo
addensamento di tessuto, che può essere un tumore) o un organo su una TAC, la
radiografia che ricostruisce il corpo a fette, e ne misurano il volume con una
precisione che a occhio non si raggiungerebbe. Nell’industria, un rilevatore
installato su una linea di produzione individua il graffio o il pezzo mal
assemblato prima che arrivi al cliente.

Nessuno di questi sistemi è infallibile, e il loro margine di errore va
comunicato con precisione. La IoU, però, non conta gli errori: misura quanto una
maschera combacia con quella vera. Una maschera con IoU $0{,}9$, ad esempio, è
una buona maschera: su dieci pixel coperti in tutto, nove sono in comune e uno
no, cioè un decimo dell'area cade nel posto sbagliato, per eccesso o per
difetto.

Su un nodulo, quel decimo può anche lasciare invariato il volume misurato,
perché la parte in eccesso e quella in difetto si compensano. Il contorno,
però, si sposta: in qualche punto entra nel tessuto sano, e in qualche altro
lascia fuori una parte del tumore.

Resta soprattutto il problema degli oggetti mancati del tutto. La IoU si
calcola fra due riquadri, quello vero e quello disegnato: per un pedone che il
rilevatore non ha visto non c'è nessuna coppia da confrontare, e quindi una
media delle IoU calcolata sulle sole coppie trovate non peggiora affatto.

Se ne accorgono invece le misure che tengono conto anche degli oggetti
mancati: la mAP, che divide per il numero degli oggetti veri, e la IoU per
classe della segmentazione, dove i pixel di un nodulo mancato entrano
nell'unione e abbassano il punteggio. In medicina o alla guida, in definitiva,
[sono le due cose insieme, il contorno approssimato e l'oggetto non visto, a
richiedere il controllo di una persona]{.pt-matita}.

Infine, né il riquadro né la maschera dicono a quanti metri si trova l'oggetto:
tutti e due stanno nel piano della foto, e la distanza si ricostruisce con
altri mezzi, quelli della {doc}`sezione su geometria e profondità
<geometria-e-profondita>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il rilevamento non dice soltanto che cosa c'è in una foto: per ogni oggetto
  disegna una cornice e le scrive accanto il nome.
- Ci sono due modi di farlo: in due tempi (prima si segnano le zone sospette,
  poi si guarda con calma dentro ciascuna) oppure in un colpo solo (una passata
  sola sull'immagine produce cornici e nomi). Il primo è nato più preciso, il
  secondo abbastanza rapido da seguire un video; poi è cambiato il modo di
  correggere, e in precisione si sono quasi raggiunti, così che a separarli
  resta soprattutto la velocità.
- La rete non disegna le cornici dal nulla: come un corniciaio, tiene pronti
  alcuni formati standard in ogni punto dell'immagine, e si limita a ritoccare
  quello più vicino all'oggetto.
- Strati diversi trovano gli oggetti piccoli e quelli grandi: la rete guarda il
  quadro una volta sola, con una fila di aiutanti a distanze crescenti, e chi
  vede l'insieme passa all'indietro, su carta lucida, quello che ha capito. Un
  oggetto di pochi puntini, però, sfugge comunque.
- Per dire quanto una cornice è giusta si guarda quanto si sovrappone a quella
  vera: l'area in comune divisa per l'area totale, da 0 a 1. Il voto
  complessivo di un rilevatore è la media dei voti calcolati per ciascuna
  categoria.
- Attorno a ogni oggetto la rete produce decine di cornici quasi uguali. Prima
  del verdetto si tiene la più sicura e si scartano quelle che le si
  sovrappongono troppo, perché altrimenti i doppioni conterebbero tutti come
  errori. Nelle folle, però, in questo modo si rischia di scartare una persona
  vera.
- Quando la cornice non basta e serve la sagoma esatta, si passa alla
  segmentazione: si colora ogni pixel secondo la sua categoria, o si distingue
  anche un pedone dall'altro. La forma tipica della rete è una U: scende per
  capire che cosa c'è, risale per dire dove, e a ogni gradino della risalita
  riprende quello che aveva visto scendendo. Le due colorazioni insieme, una
  tinta per categoria e una per ogni individuo, formano la segmentazione
  panottica.
- Nessuno di questi sistemi è infallibile, e gli errori sono di due tipi: i
  contorni approssimati e gli oggetti mancati del tutto. Questi ultimi non
  compaiono nella sovrapposizione di una coppia, mentre il voto complessivo li
  conta, perché divide per il numero degli oggetti veri.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il rilevamento di oggetti (*object detection*) predice per ogni oggetto,
  insieme, un riquadro e una classe.
- I rilevatori si dividono in due famiglie: quelli a due stadi (R-CNN, Faster
  R-CNN), storicamente più accurati, e quelli a uno stadio (YOLO, SSD), più
  veloci. La *focal loss* ha in gran parte risolto lo squilibrio fra oggetti e
  sfondo che causava il divario di accuratezza, e la velocità è rimasta la
  differenza principale. Esiste poi una terza via, i rilevatori a predizione di
  insieme (DETR), che abbinano una a una le risposte della rete agli oggetti
  veri (due insiemi distinti, per cui l'abbinamento si dice *bipartito*) ed
  eliminano per costruzione sia le ancore sia la NMS.
- Le anchor box forniscono alla rete riquadri di partenza a più scale e
  proporzioni, e la rete predice piccoli offset invece di costruire i riquadri
  dal nulla.
- La FPN ricava dai $\mathbf{C}_l$ della rete una piramide
  $\mathbf{P}_2, \dots, \mathbf{P}_6$, con un percorso dall'alto in basso e
  connessioni laterali, tutta a $d = 256$ canali perché le teste sono
  condivise. Ogni regione si legge dal livello adatto alla sua dimensione,
  $l = \lfloor 4 + \log_2(\sqrt{wh}/224)\rfloor$ troncato a $\{2, \dots, 5\}$.
- La IoU misura la sovrapposizione fra il riquadro predetto e quello reale, e
  non è un tasso di errore. La mAP (*mean Average Precision*) riassume in un
  numero solo la qualità complessiva del rilevatore, e nel calcolarla si
  accoppia ogni oggetto a una sola predizione, per cui i doppioni contano come
  errori.
- Prima della valutazione la non-maximum suppression elimina i doppioni: tiene
  il riquadro con il punteggio più alto e scarta quelli che gli si sovrappongono
  oltre una soglia di IoU, con un costo quadratico nel caso peggiore. Nelle
  scene affollate sopprime anche oggetti veri; la Soft-NMS, invece di scartare
  quei riquadri, ne abbassa la confidenza.
- La segmentazione semantica (FCN, U-Net) assegna un'etichetta a ogni pixel;
  quella di istanza (Mask R-CNN) separa anche i singoli oggetti. Le *skip
  connection* fra encoder e decoder nascono con la FCN, e la U-Net ne
  generalizza la forma concatenando le mappe a ogni livello. La segmentazione
  panottica unisce le due varianti in un compito solo (le *things* si contano
  per istanza, lo *stuff* si etichetta per sola classe).
- La convoluzione trasposta riporta le mappe a piena risoluzione con un
  ingrandimento *appreso*, che può produrre artefatti a scacchiera, cioè
  griglie regolari che compaiono nell'uscita; la sola divisibilità fra kernel e
  stride non basta a evitarli.
```

`````
