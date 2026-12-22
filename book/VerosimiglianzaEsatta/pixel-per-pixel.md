---
titolo_ricerca: "Modelli autoregressivi: PixelCNN pixel per pixel"
descrizione: "Come si genera un'immagine un pixel alla volta: un ordine fra i
  pixel, una convoluzione mascherata, il codice di PixelCNN e dove la famiglia è
  tornata."
---
# Un pixel alla volta

L'idea di generare un dato una parte alla volta è già comparsa più volte. Nel
{doc}`capitolo sui Transformer </Transformers/overview>` il testo si genera una
parola alla volta; in quello sull'audio il suono si produce un simbolo alla
volta e, prima ancora, con WaveNet, un campione dell'onda alla volta. Lo schema
è sempre lo stesso: si dispongono le parti del dato in sequenza e si addestra la
rete a prevedere ciascuna parte a partire da quelle che la precedono. La
probabilità del dato intero è allora il prodotto delle probabilità delle
singole parti, ciascuna condizionata alle parti precedenti: è la regola della
catena della probabilità. Ad esempio, se la prima parola di una frase ha
probabilità un decimo e la seconda, sapendo la prima, ha probabilità un mezzo,
la coppia ha probabilità un ventesimo.

Il calcolo non comporta nessuna approssimazione: quel prodotto *è* la
probabilità del dato, e non una sua stima. Ogni fattore, inoltre, è una
probabilità vera, perché è una distribuzione su un numero finito di
possibilità, e i valori che assegna sommano a uno.

Lo stesso schema si applica alle immagini, e la sua storia è più lunga di quella
dei modelli che lo hanno reso celebre. Le reti che esprimono la probabilità di
un dato a molte dimensioni come prodotto di probabilità condizionate risalgono
almeno ai primi anni Novanta. Nel 2011 il NADE di Hugo Larochelle e Iain Murray
trasforma l'idea in un modello neurale che si addestra e si valuta senza
approssimazioni {cite}`larochelle2011neural`. Nel 2015 Lucas Theis e Matthias
Bethge modellano le immagini con reti LSTM che le percorrono lungo le due
dimensioni {cite}`theis2015generative`.

Nel gennaio del 2016 Aäron van den Oord, Nal Kalchbrenner e Koray Kavukcuoglu
{cite}`oord2016pixel` realizzano l'idea su larga scala, con una rete che
«predice in sequenza i pixel di un'immagine lungo le due dimensioni spaziali».
WaveNet, che la {doc}`sezione sul generare suono
</Audio/generazione-audio>` racconta come la pietra miliare del suono generato,
è la sorella minore di questo lavoro: viene dallo stesso laboratorio, è dello
stesso anno e usa la stessa idea sull'onda sonora invece che sulla griglia
dei pixel.

Per estendere lo schema a un'immagine servono due cose: un ordine fra i pixel
e una convoluzione che lo rispetti. La difficoltà sta nella seconda.

## Primo: un ordine

Le parole di una frase hanno un ordine naturale, i pixel di un'immagine no.
[Bisogna dunque sceglierne uno e non cambiarlo più]{.pt-matita}. Si procede
riga per riga, da sinistra a destra, come nella lettura, e in un'immagine a
colori si fissa anche un ordine fra i tre canali di ciascun pixel, cioè fra il
rosso, il verde e il blu. La scelta è arbitraria, e nessuno sostiene che sia la
migliore. L'unico requisito è che resti fissa, perché soltanto rispetto a un
ordine stabilito le parole «prima» e «dopo» hanno un significato.

Fissato l'ordine, la probabilità di un'immagine è il prodotto delle probabilità
dei suoi pixel, ciascuna condizionata a tutti i pixel che nell'ordine di
lettura vengono prima. Ad esempio, un'immagine di $32 \times 32$ pixel in bianco
e nero dà 1.024 fattori, uno per pixel. Ciascun fattore è una distribuzione sui
256 livelli di grigio, quindi anche qui una probabilità vera, che somma a uno, e
non un punteggio da normalizzare in un secondo tempo.

## Secondo: una convoluzione che guarda solo indietro

Il {doc}`capitolo sul deep learning </DeepLearning/overview>` ha spiegato
perché su un'immagine si usa una convoluzione e non uno strato denso. La
convoluzione calcola l'uscita in un punto con un filtro, una piccola
griglia quadrata di pesi applicata a un intorno del pixel, che comprende i
vicini in tutte le direzioni. [Qui «tutte le direzioni» è ciò che non si può
ammettere]{.pt-matita}, perché l'intorno contiene anche pixel che nell'ordine di
lettura vengono dopo. Se la rete li vede mentre prevede un pixel, il prodotto
delle probabilità condizionate non è più una probabilità.

Il vincolo di guardare soltanto indietro si impone sui pesi con la
**convoluzione mascherata** (*masked convolution*): si moltiplica il filtro,
elemento per elemento, per una maschera di zeri e di uni, che azzera i pesi
delle posizioni successive nell'ordine di lettura. In un filtro $3 \times 3$
restano attive le tre caselle della riga superiore e quella a sinistra del
centro, mentre si azzerano la casella a destra del centro e le tre della riga
inferiore. Resta da decidere che cosa fare della casella centrale.

Al primo strato la casella centrale contiene il pixel vero, cioè proprio il
valore da prevedere. Se restasse attiva, la rete imparerebbe in pochi passi di
addestramento a copiare la risposta dalla domanda, e si otterrebbe un modello
con verosimiglianza perfetta e utilità nulla. Per questo il primo strato usa la
maschera di **tipo A**, che azzera anche il centro, cioè cinque caselle su nove
in tutto.

Dal secondo strato in poi, invece, la casella centrale contiene il valore che
lo strato precedente ha calcolato in quella posizione a partire dai soli pixel
già letti, perché la maschera di tipo A aveva escluso il pixel vero. Azzerarla
sarebbe uno spreco, e la si lascia attiva: è la maschera di **tipo B**, che
azzera quattro caselle.

## Il codice, e una sorpresa

La proprietà che le maschere devono garantire, cioè che l'uscita in ogni
posizione dipenda soltanto dai pixel che la precedono, prende il nome di
**causalità**. Il modo più diretto di verificarla è calcolare il gradiente
dell'uscita rispetto all'ingresso: se, al variare di un pixel, l'uscita in una
certa posizione non cambia, quel pixel non è entrato nel calcolo di
quell'uscita.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


class ConvMascherata(nn.Conv2d):
    """Convoluzione che puo' guardare solo i pixel gia' visitati.

    Ordine di scansione: riga per riga, da sinistra a destra. Il tipo 'A'
    esclude anche il pixel centrale (serve al primo strato: se lo vedesse, il
    modello imparerebbe a copiarlo); il tipo 'B' lo include, perche' da li' in
    poi il centro non e' piu' il pixel vero ma un riassunto legittimo.
    """

    def __init__(self, tipo, *a, **kw):
        super().__init__(*a, **kw)
        _, _, kh, kw_ = self.weight.shape
        m = torch.ones(kh, kw_)
        m[kh // 2, kw_ // 2 + (1 if tipo == "B" else 0):] = 0   # resto della riga
        m[kh // 2 + 1:] = 0                                      # tutte le righe sotto
        self.register_buffer("maschera", m)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.maschera, self.bias,
                        self.stride, self.padding, self.dilation, self.groups)


def campo_visivo(n_strati, rif=(8, 4), n=9):
    """Quali pixel entrano DAVVERO nel conto per il pixel `rif`?

    Non lo deduciamo dalle maschere: lo chiediamo al gradiente. Se muovendo un
    pixel l'uscita in `rif` non cambia, quel pixel non e' stato guardato.

    L'attivazione e' una LeakyReLU e non una ReLU: l'ingresso e' tutto zeri,
    quindi ogni pre-attivazione vale il proprio bias, e una ReLU con bias
    negativo ha derivata nulla su tutta la mappa. Quel canale spegnerebbe un
    cammino del gradiente, e la sonda direbbe "mai guardato" di un pixel che
    la maschera lascia passare: falsi negativi che dipendono dal seme.
    """
    strati = [ConvMascherata("A", 1, 8, 3, padding=1), nn.LeakyReLU(0.1)]
    for _ in range(n_strati - 2):
        strati += [ConvMascherata("B", 8, 8, 3, padding=1), nn.LeakyReLU(0.1)]
    strati.append(ConvMascherata("B", 8, 1, 3, padding=1))
    x = torch.zeros(1, 1, n, n, requires_grad=True)
    nn.Sequential(*strati)(x)[0, 0, rif[0], rif[1]].backward()
    return x.grad[0, 0].abs() > 0


N, RIF = 9, (8, 4)
prima = torch.tensor([[(r * N + c) < (RIF[0] * N + RIF[1]) for c in range(N)]
                      for r in range(N)])

for L in (6, 12, 24):
    visto = campo_visivo(L, RIF, N)
    print(f"{L:2d} strati | pixel del futuro guardati: {int((visto & ~prima).sum())}"
          f" | pixel del passato mai guardati: {int((prima & ~visto).sum())}")

print("\ncampo visivo con 24 strati ('#' visto, '.' passato mai visto, "
      "' ' futuro):")
visto = campo_visivo(24, RIF, N)
for r in range(N):
    print("   " + " ".join("#" if visto[r, c] else ("." if prima[r, c] else " ")
                           for c in range(N)))
```

```text
 6 strati | pixel del futuro guardati: 0 | pixel del passato mai guardati: 24
12 strati | pixel del futuro guardati: 0 | pixel del passato mai guardati: 6
24 strati | pixel del futuro guardati: 0 | pixel del passato mai guardati: 6

campo visivo con 24 strati ('#' visto, '.' passato mai visto, ' ' futuro):
   # # # # # # # # #
   # # # # # # # # #
   # # # # # # # # #
   # # # # # # # # #
   # # # # # # # # #
   # # # # # # # # .
   # # # # # # # . .
   # # # # # # . . .
   # # # #
```

Il primo conteggio, quello dei pixel del futuro guardati, è nullo alle tre
profondità provate e, per come sono fatte le maschere, lo sarebbe a qualunque
altra profondità: nessun pixel che nell'ordine di lettura viene dopo
contribuisce all'uscita, cioè le maschere garantiscono la causalità.

La sorpresa sta nel secondo conteggio, quello dei pixel del passato mai
guardati. Con sei strati ne restano fuori ventiquattro, perché la rete non
arriva ancora così lontano, e a questo una profondità maggiore pone rimedio:
con dodici strati ne restano fuori soltanto sei. Con ventiquattro strati,
però, ne restano fuori ancora sei, [una zona che quelle maschere non
raggiungono a nessuna profondità]{.pt-matita}: è il triangolo che nella mappa
sale a destra del pixel da indovinare.

Questa zona si chiama **punto cieco** (*blind spot*), e il lavoro che l'ha
individuata la descrive in una riga: le PixelCNN «hanno un punto cieco nel
campo recettivo che non può essere usato per fare predizioni»
{cite}`oord2016conditional`. La {numref}`fig-campo-cieco` mostra il campo
strato per strato: si allarga fin dove può arrivare, mentre i sei quadretti
tratteggiati che salgono a destra del pixel da indovinare restano spenti anche
quando tutti gli altri pixel che vengono prima si sono accesi.

```{figure} ../figures/campo-cieco.svg
:name: fig-campo-cieco
:alt: "Una griglia di nove per nove quadretti con il pixel da indovinare in basso al centro. Al crescere della profondità della rete i quadretti che entrano nel campo visivo si accendono, partendo dai vicini e allargandosi verso l'alto a sinistra; i quadretti che vengono dopo nell'ordine di lettura restano spenti, come è giusto, e un triangolo di sei quadretti appena sopra e a destra del pixel da indovinare resta spento pur venendo prima: è il punto cieco, e non si accende nemmeno con ventiquattro strati."
:width: 92%

Il campo visivo cresce con la profondità, il punto cieco no. In terracotta il
pixel da indovinare, in teal (il verde-azzurro scuro) quello che la rete
arriva a guardare; i quadretti tratteggiati in ocra vengono prima nell'ordine
di lettura, quindi la rete avrebbe tutto il diritto di guardarli, e non li
guarderà mai. Quelli grigi vengono dopo, e restano spenti giustamente.
```

La causa del punto cieco è geometrica. I filtri sono $3 \times 3$, quindi ogni
strato allarga la vista di una casella per lato. Verso sinistra e verso l'alto
la casella in più si guadagna a ogni strato; verso destra no, perché sulla riga
corrente la maschera si ferma al centro, e l'unico modo di estendersi a destra
è passare per la riga superiore. Di conseguenza, ogni colonna guadagnata a
destra richiede una riga guadagnata verso l'alto. Ne risulta un cono che verso
sinistra si apre in fretta e verso destra sale in diagonale, mentre il passato
vero, quello dell'ordine di lettura, comprende tutte le righe superiori,
fino al bordo destro.

Il lavoro che ha individuato il punto cieco ne propone anche il rimedio:
dividere la convoluzione in due pile di strati, che lavorano in parallelo. La
pila **verticale** guarda tutte le righe superiori senza maschera, e quindi il
suo campo cresce a rettangolo; la pila **orizzontale** guarda soltanto la riga
corrente, fino al pixel. La verticale passa la propria uscita all'orizzontale,
e mai il contrario, perché il passaggio inverso porterebbe nella verticale
pixel che nell'ordine di lettura vengono dopo. La predizione esce dalla pila
orizzontale. Il campo resta finito e cresce con la profondità come prima, ma
non ha più zone cieche. La verosimiglianza migliora, anche se non tutto il
miglioramento si deve alle due pile, perché gli autori cambiano anche le
funzioni di attivazione.

`````{tab} Elementare

In mezzo a una pagina c'è una parola coperta, e tu puoi leggere tutto quello che
viene prima. Il gioco consiste nell'indovinarla, poi nell'indovinare la
successiva, e così via fino in fondo. Ogni parola riceve un punteggio, la
probabilità con cui l'avevi prevista, e il punteggio della pagina intera è il
prodotto dei punteggi delle singole parole. Ad esempio, se indovini la prima
parola con probabilità un mezzo e la seconda, sapendo la prima, con probabilità
un terzo, le due parole insieme valgono un sesto.

Per dare il punteggio a una pagina già scritta basta un passaggio solo, perché
le parole ci sono tutte e si possono coprire e indovinare insieme. Per
scrivere una pagina nuova, invece, bisogna indovinare una parola, scriverla, e
solo dopo passare alla successiva.

Perché nessuno possa barare, ti danno degli occhiali che guardano soltanto
all'indietro. La prima lente copre anche la parola da indovinare, altrimenti
avresti la risposta sotto gli occhi. Attraverso le lenti successive non leggi
più la pagina, ma gli appunti presi con la lente precedente, e al centro di
quegli appunti c'è soltanto ciò che hai scritto senza vedere la risposta: per
questo quelle lenti possono lasciarlo scoperto.

Gli occhiali, però, hanno una fessura storta. Sulla riga che stai leggendo vedi
all'indietro fin dove arriva la lente; sulle righe superiori la vista si ferma
prima verso destra, e il tratto che ti sfugge è più lungo proprio sulla riga
appena sopra la tua, quella che ti servirebbe di più. Sovrapponendo più
lenti la vista arriva più lontano, ma la forma della fessura non cambia: le
parole che non vedi restano fuori, eppure nessuno ti aveva vietato di leggerle.

Che la rete non guardi certi pixel può dipendere da due difetti diversi. Con sei
strati la rete non arriva abbastanza lontano: è miopia, e si cura con la
profondità. Con ventiquattro strati la portata basta, ma restano fuori sempre
gli stessi pixel: sei, sulla piccola griglia di prova, mentre su un'immagine
vera il triangolo cieco è molto più largo. È il punto cieco, e lì la profondità
non serve più a niente, perché il limite sta nella forma dello strumento, e per
superarlo bisogna cambiare quella forma.

Il rimedio del 2016 consiste nel mettere due fessure al posto di una: la prima
guarda tutte le righe superiori da un lato all'altro, la seconda la riga
corrente da sinistra. Ciò che vede la prima passa alla seconda, e mai il
contrario: altrimenti la prima si ritroverebbe davanti parole che non ha il
diritto di vedere, e il gioco tornerebbe truccato.

Conta anche il modo in cui si risponde. Nel gioco la risposta è una parola, e
le parole non sono ordinate su una scala: nessuna si trova in mezzo fra altre
due. La rete, invece, sceglie fra 256 gradazioni di grigio, e le gradazioni
stanno su una scala, dove il 128 e il 129 sono vicini. Chi le tratta come 256
nomi di un elenco butta via un'informazione che ha già; chi risponde con una
curva disegnata sulla scala impara prima e indovina meglio.

La lezione vale ben oltre le immagini: quando un modello non arriva a un
risultato, prima di ingrandirlo bisogna chiedersi se la sua architettura possa
arrivarci in linea di principio.

`````

`````{tab} Superiore

La fattorizzazione si ottiene applicando la regola della catena a un
ordinamento totale dei pixel:

$$
p(\mathbf{x}) = \prod_{i=1}^{D} p\big(x_i \mid x_1, \dots, x_{i-1}\big),
$$

dove $x_i$ è l’$i$-esimo valore nell'ordine di scansione e il condizionamento a
tutti i valori precedenti si abbrevia con $\mathbf{x}_{<i}$. Il numero $D$ di
valori che compongono il dato è $n^2$ per un'immagine $n \times n$ in scala di
grigi, e $3n^2$ per un'immagine a colori quando, come in PixelRNN e PixelCNN, i
tre canali sono ordinati all'interno di ciascun pixel. Ogni fattore è una
distribuzione categorica su 256 livelli, normalizzata per costruzione. Ne segue
che la log-verosimiglianza $\log p(\mathbf{x})$ è esatta e si calcola con un
solo passaggio in avanti, perché durante l'addestramento tutti i contesti sono
disponibili contemporaneamente (*teacher forcing*).

È questa l'asimmetria caratteristica della famiglia: la valutazione richiede un
passaggio, il campionamento ne richiede $D$. I $D$ passaggi equivalgono a $D$
valutazioni complete della rete solo se a ogni passo si ricalcola tutto.
Conservando le attivazioni già calcolate, ogni passo aggiorna soltanto ciò che
il nuovo valore modifica, e su PixelCNN++ la generazione diventa fino a 183
volte più veloce {cite}`ramachandran2017fast`. Il numero di passi in sequenza,
tuttavia, resta $D$.

La scelta dell'ordine di scansione non è indifferente. Per un modello perfetto
ogni ordine dà la stessa $p(\mathbf{x})$, perché la regola della catena vale in
qualunque ordine; per un modello addestrato questo non accade. DeepNADE
{cite}`uria2014deep` addestra, con parametri condivisi, un modello per ogni
ordine delle variabili, e osserva che le stime ottenute con ordini diversi non
coincidono.

Le maschere impongono il vincolo di causalità sui pesi:
$\mathbf{W} \leftarrow \mathbf{W} \odot \mathbf{M}$, con $\mathbf{M}$ binaria,
di tipo A al primo strato e di tipo B negli strati successivi. Qui la maschera
moltiplica i pesi, mentre la $\mathbf{M}$ dell'attenzione si somma ai
punteggi. È la stessa idea con cui MADE {cite}`germain2015made` maschera i pesi
di un autoencoder densamente connesso; NADE, invece, calcola ogni fattore dai
soli valori che lo precedono, con pesi condivisi fra i fattori.

In scala di grigi il tipo A azzera il centro. A colori azzera, nel pixel
centrale, il canale che si sta predicendo e quelli che lo seguono nell'ordine, e
lascia passare quelli già predetti (il rosso per il verde, il rosso e il verde
per il blu); il tipo B aggiunge soltanto la connessione di ciascun canale con
sé stesso {cite}`oord2016pixel`. La composizione degli strati resta causale
grazie al primo: il tipo B conserva la dipendenza dal centro, il tipo A la
elimina, ed eliminarla una volta sola, all'ingresso, basta per tutta la pila. È
proprio ciò che verifica il test sul gradiente: detta $\mathbf{o}_i$ l'uscita
della rete in posizione $i$ (il vettore dei 256 punteggi da cui la softmax
ricava la distribuzione di $x_i$), si ha $\partial \mathbf{o}_i / \partial x_j
= \mathbf{0}$ per ogni $j \geq i$ nell'ordine di scansione, a qualunque
profondità.

Il punto cieco dipende dalla realizzazione del vincolo, non dal vincolo
stesso. La maschera tronca la riga corrente al centro, quindi verso destra
l'espansione del campo recettivo guadagna al più una colonna per ogni riga
guadagnata verso l'alto. Il bordo destro del campo sale
perciò a $45^\circ$, invece di coprire tutto il semipiano che l'ordinamento
consentirebbe, e la regione compresa fra quella retta e il bordo dell'immagine
non è raggiungibile a nessuna profondità. Con filtri $3 \times 3$ il punto
cieco arriva a coprire, secondo gli autori, «fino a un quarto del campo
recettivo potenziale».

Il rimedio proposto in {cite}`oord2016conditional` fattorizza il filtro in due
pile: la verticale, non mascherata, opera sulle righe strettamente superiori
(campo rettangolare, nessun punto cieco); l'orizzontale, mascherata, opera
sulla riga corrente. L'uscita della verticale entra nell'orizzontale attraverso
una convoluzione $1\times1$, e non nel verso opposto, perché il collegamento
inverso darebbe alla verticale i pixel sotto e a destra, e romperebbe la
fattorizzazione. La predizione esce dall'orizzontale. Lo stesso lavoro
sostituisce inoltre la ReLU con un'unità *gated* in stile LSTM, e condiziona la
distribuzione anche a un vettore esterno: per questo il titolo parla di
generazione condizionale.

Le due pile e le unità *gated*, insieme, portano il PixelCNN su CIFAR-10 da
$3{,}14$ a $3{,}03$ bit per dimensione (il numero medio di bit necessari per
ciascun valore dell'immagine, da minimizzare). Il valore resta di poco più alto
del $3{,}00$ del PixelRNN, che però è molto più lento da addestrare, perché una
ricorrenza sui pixel non si parallelizza come una convoluzione. Il PixelRNN
esiste in due varianti, ciascuna con una propria LSTM bidimensionale. La *Row
LSTM* elabora una riga alla volta con una convoluzione $k \times 1$ sullo stato
della riga precedente, e ha un campo recettivo triangolare; la *Diagonal
BiLSTM* scorre lungo le diagonali dell'immagine inclinata e copre tutto il
contesto passato, ed è questa a ottenere il $3{,}00$.

WaveNet affronta in una dimensione un problema diverso: un campo recettivo
troppo corto. Con filtri causali di lunghezza $k$ ogni strato allunga il campo
di $k - 1$ posizioni; con convoluzioni causali *dilatate*, raddoppiando la
dilatazione a ogni strato, il campo di $L$ strati con $k = 2$ arriva a $2^L$
posizioni anziché a $L + 1$.

Fra i successori, **PixelCNN++** {cite}`salimans2017pixelcnn` sostituisce la
distribuzione categorica su 256 livelli con una **miscela di logistiche
discretizzate** (*discretized logistic mixture*). Per una categorica il livello
128 e il livello 129 sono due simboli senza alcuna relazione; una miscela
continua, che viene poi discretizzata, recupera l'ordinamento dei valori, e gli
autori osservano che in questo modo l'addestramento accelera. Questa modifica,
insieme ad altre quattro, porta il risultato su CIFAR-10 a $2{,}92$. Una delle
quattro cambia anche il costo del campionamento. PixelCNN++ condiziona ogni
pixel ai pixel precedenti presi per intero, invece che ai singoli canali, e ne
predice insieme i tre valori: la dipendenza del verde dal rosso, e del blu da
entrambi, passa per le medie della miscela. I passaggi sequenziali scendono
così da $3n^2$ a $n^2$.

`````

## Perché non ha vinto sulle immagini, e dove è tornata

Il punto debole di questi modelli è il campionamento. Valutare la probabilità
di un'immagine richiede un passaggio della rete; generarne una ne richiede uno
per valore, in sequenza, perché il valore numero mille si può estrarre solo
dopo che il novecentonovantanovesimo è stato fissato. Per una fotografia a
colori di $256 \times 256$ pixel servono
$256 \times 256 \times 3 = 196.608$ passaggi sequenziali, contro l'unico
passaggio di una GAN o di un flusso, come quello descritto nella sezione
{doc}`I flussi normalizzanti <flussi>`. Nel numero di passi consecutivi la
differenza supera i cinque ordini di grandezza. Un'implementazione più
efficiente rende ciascun passo meno oneroso, ma non ne riduce il numero, perché
è la fattorizzazione stessa a imporre la sequenza.

Per questo, sulle immagini, l'idea è tornata spostandosi su un altro livello di
rappresentazione. [Niente obbliga gli elementi da mettere in ordine a essere
pixel]{.pt-matita}: se prima si comprime l'immagine in una piccola griglia di
simboli, o token, presi da un catalogo, i passaggi sequenziali si riducono
drasticamente. Ne sono un esempio il VQ-VAE dei {doc}`modelli latenti
</ModelliLatenti/il-latente-che-si-usa>` e il suo successore con perdita
avversaria, il VQ-GAN della {doc}`sezione sulle evoluzioni delle GAN
</GAN/applicazioni-evoluzioni>`. Il VQ-GAN riduce $256 \times 256$ pixel a
$16 \times 16$ caselle, cioè 256 posizioni: i passaggi scendono da 196.608 a
256, settecentosessantotto volte di meno, e per generare i simboli in sequenza
basta un Transformer.

È in questa forma che l'autoregressione sulle immagini compare nei modelli che
trattano testo e immagini come un'unica sequenza di simboli, come Chameleon,
descritto nella {doc}`sezione sulla fusione precoce
</VisioneLinguaggio/fusione-precoce-tardiva>`.

Spostandosi dai pixel ai token, però, si perde la verosimiglianza
dell'immagine: quella che si calcola è la verosimiglianza dei token. La
compressione dai pixel al catalogo scarta informazione, e il numero calcolato
non dice più niente su ciò che è andato perduto. Chi vuole il $\log p$
dell'immagine vera deve restare sui pixel, oppure cambiare famiglia e passare
ai {doc}`flussi normalizzanti </VerosimiglianzaEsatta/flussi>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il metodo è lo stesso con cui un modello genera un testo una parola alla
  volta, applicato a una griglia. Si sceglie un ordine (riga per riga, come si
  legge), e la probabilità di un'immagine è il prodotto delle probabilità di
  ogni pixel, dato tutto ciò che viene prima. Non c'è nessuna approssimazione,
  e per misurarla basta un passaggio solo.
- Per rispettare l'ordine si maschera in parte la convoluzione: si spengono le
  caselle del filtro che guardano nel futuro. Al primo strato si spegne anche
  quella centrale, perché lì c'è il pixel che stiamo cercando di indovinare, e
  vederlo vorrebbe dire copiare la risposta dalla domanda. Dal secondo strato in
  poi la si lascia accesa, perché al centro c'è soltanto ciò che lo strato
  precedente ha calcolato senza vedere la risposta.
- La maschera ha però un difetto: lascia fuori un triangolo di pixel che vengono
  prima e che la rete non guarderà mai, per quanto la si renda profonda. È il
  punto cieco, e la profondità non lo elimina: per eliminarlo bisogna cambiare
  la forma della fessura, cioè usarne due.
- Generare è lentissimo, perché bisogna procedere un pixel alla volta: per una
  fotografia servono quasi duecentomila passaggi, contro l'unico di una GAN.
  Per questo oggi la stessa idea si applica a elementi più grandi dei pixel (i
  simboli del catalogo del VQ-GAN), e i passaggi diventano poche centinaia. In
  questo caso, però, la probabilità esatta vale per i simboli e non più per
  l'immagine.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Su un ordinamento totale dei pixel vale
  $\log p(\mathbf{x}) = \sum_i \log p(x_i \mid \mathbf{x}_{<i})$, e ogni
  fattore è una categorica su 256 livelli. Ne seguono la normalizzazione per
  costruzione e la verosimiglianza esatta; la valutazione richiede un
  passaggio (*teacher forcing*), il campionamento $D$ passaggi sequenziali,
  uno per valore del dato.
- La causalità si impone sui pesi,
  $\mathbf{W} \leftarrow \mathbf{W} \odot \mathbf{M}$, con la maschera di
  tipo A al primo strato (che azzera il centro) e di tipo B negli strati
  successivi. Si conserva per composizione, e il test sul gradiente la
  verifica invece di darla per scontata.
- Il punto cieco {cite}`oord2016conditional` è un artefatto della
  realizzazione, non del vincolo: il bordo destro del campo recettivo sale a
  $45^\circ$ invece di coprire il semipiano che l'ordinamento consentirebbe, e
  con filtri $3 \times 3$ la zona persa può arrivare a un quarto del campo
  potenziale. Il rimedio consiste nel fattorizzare la convoluzione in una pila
  verticale (non mascherata) e una orizzontale (mascherata), con la verticale
  che alimenta l'orizzontale e non viceversa; insieme alle unità *gated*, porta
  il PixelCNN su CIFAR-10 da $3{,}14$ a $3{,}03$ bit per dimensione.
- PixelCNN++ {cite}`salimans2017pixelcnn` sostituisce la softmax su 256 livelli
  con una miscela di logistiche discretizzate, che recupera l'ordinamento fra
  livelli adiacenti perso dalla categorica. Questa modifica, insieme ad altre
  quattro, porta il risultato su CIFAR-10 a $2{,}92$; una delle quattro, il
  condizionamento ai pixel interi, riduce il campionamento a $n^2$ passaggi.
- Il collo di bottiglia è il campionamento sequenziale: $D$ passaggi, che la
  memorizzazione delle attivazioni rende più leggeri ma non riduce di numero.
  Spostando l'autoregressione dai pixel a token discreti (VQ-GAN) si passa da
  $196.608$ a $256$ passaggi, ma la verosimiglianza diventa quella dei token, e
  non più quella dell'immagine.
```

`````
