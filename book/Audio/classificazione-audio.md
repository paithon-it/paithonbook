---
titolo_ricerca: "Classificazione audio: riconoscere i suoni"
descrizione: "Come un modello assegna un'etichetta a un suono: dallo
  spettrogramma alla classe, il dataset AudioSet e l'Audio Spectrogram
  Transformer."
---
# Riconoscere i suoni: classificazione e tagging

Chiudi gli occhi in una stanza e prova a nominare i suoni che senti: il ronzio
del frigorifero, un'auto che passa, il tuo stesso respiro. Il cervello lo fa
di continuo, in sottofondo e senza fatica, eppure insegnarlo a una macchina
è sorprendentemente difficile. Nella sezione {doc}`Dal suono alle feature
</Audio/dal-suono-alle-feature>` abbiamo
visto come trasformare un suono in un'immagine, lo spettrogramma, che il gruppo
di Potter chiamava «parola visibile». Una volta compiuto questo passaggio, la
domanda «che suono è questo?» diventa in gran parte un problema di *visione*.
Un latrato, un vetro che si rompe, una corda di chitarra pizzicata lasciano
ciascuno sullo spettrogramma una firma diversa (bande, righe verticali,
macchie), e riconoscere forme di questo genere è ciò che una rete addestrata
sulle immagini sa fare bene. Il problema, però, non è del tutto di visione:
sullo spettrogramma i due assi non hanno lo stesso significato, e su questo
punto il suono smette di somigliare a una foto.

Sistemi di questo tipo ascoltano le foreste per accorgersi di una motosega
dove non dovrebbe esserci, riconoscono il canto di un uccello registrato dal
telefono di un escursionista, avvisano quando in casa si rompe un vetro. In
tutti questi casi si ascoltano suoni diversi dalla voce, e la domanda da porre
al suono diventa «che cosa sta suonando» invece di «che cosa hai detto».

## Dallo spettrogramma alla classe

Il punto di partenza è quello costruito nella prima sezione, [Dal suono alle
feature](dal-suono-alle-feature.md): l'onda diventa una tabella con il tempo su
un asse e le frequenze sull'altro, e le frequenze sono riscritte come le
percepisce l'orecchio (lo spettrogramma log-mel). Da quel momento il suono è
un'immagine, e riconoscere immagini è il compito delle reti convoluzionali, in
sigla CNN, lo stesso tipo di rete che nel {doc}`capitolo di visione
</VisioneArtificiale/overview>` riconosceva un gatto in una foto.

`````{tab} Elementare

Lo spettrogramma è una **radiografia del suono**: una lastra su cui ogni
rumore lascia una sagoma riconoscibile. Un fischio è una riga sottile e netta
che sale; una vocale è fatta di bande orizzontali parallele; un vetro che si
rompe è uno schizzo verticale improvviso, pieno di frequenze alte tutte
insieme. Il medico impara a leggere le lastre a forza di vederne, e con una
rete neurale si fa lo stesso: le si mostrano migliaia di spettrogrammi già
etichettati, finché impara a collegare ogni sagoma al nome del suono. Non
serve un metodo nuovo, perché la rete è dello *stesso* tipo di quella che
riconosce i gatti nelle foto: per lei, ormai, il suono *è* una foto.

C'è però una cosa che il medico sa e la rete no: sulla lastra, spostarsi a
destra e spostarsi in alto non sono la stessa cosa. La stessa macchia spostata
a destra è lo stesso latrato mezzo secondo dopo; spostata in alto è un suono
più acuto, cioè un'altra vocale, un'altra nota, un altro strumento. La rete,
invece, cerca le sagome in ogni punto allo stesso modo, in basso come in alto,
come se una sagoma spostata verso l'alto fosse ancora lo stesso suono. È qui
che la lastra sonora smette di essere una foto: in una foto un gatto più in
alto è ancora un gatto, mentre [sulla lastra un fischio più in alto è un altro
fischio]{.pt-matita}. La rete funziona comunque, perché le sagome che contano
sono piccole, ma l'ipotesi su cui si basa, presa alla lettera, è falsa.
Correggerla è facile: accanto a ogni riga della lastra si scrive a quale
altezza si trova, e la rete impara a tenerne conto.

La somiglianza con le foto offre anche un vantaggio. Una rete che ha già
passato mesi a guardare fotografie ha imparato a riconoscere bordi, macchie,
righe e motivi che si ripetono, cioè proprio le forme che compaiono sulla
lastra sonora. Per questo non si riparte da zero: alla rete si mostrano
spettrogrammi finché si abitua alle lastre, e in poco tempo impara a leggere
anche quelle.

`````

`````{tab} Superiore

Lo spettrogramma log-mel è una matrice $\mathbf{S} \in \mathbb{R}^{F \times T}$,
con $F$ bande di frequenza (tipicamente 64 o 128) e $T$ finestre temporali. La
trattiamo come un'immagine a un solo canale, l'analogo di una foto in scala di
grigi, e la forniamo in ingresso a una CNN 2D, i cui filtri convoluzionali
scorrono contemporaneamente sull'asse del tempo e su quello della frequenza.
La pipeline, convoluzione + non linearità + pooling, è esattamente quella
della [classificazione di
immagini](../VisioneArtificiale/classificazione-transfer.md), con un'unica
differenza concettuale: qui i due assi non sono omogenei, perché uno
rappresenta il tempo e l'altro la frequenza.

Questa differenza non riguarda la località, che non è in discussione (una
firma sonora è un motivo locale nel piano tempo–frequenza, come un occhio lo è
in una foto), ma la condivisione dei pesi. Ogni strato convoluzionale applica
gli stessi filtri a ogni banda, e per questo è *equivariante* per traslazione:
un motivo spostato produce la stessa risposta, spostata anch'essa. Il pooling,
soprattutto quello globale finale, trasforma poi l'equivarianza in
*invarianza*, e la rete completa assume che traslare un motivo non ne cambi la
classe. Lungo il tempo questa è una simmetria vera, perché un latrato resta un
latrato anche mezzo secondo dopo. Lungo la frequenza non lo è: su una scala
quasi logaritmica traslare verso l'alto equivale a trasporre, e la
trasposizione cambia la vocale, la nota, lo strumento. [La rete funziona
comunque, perché i motivi utili restano locali, ma questo bias è soltanto
approssimato]{.pt-matita}, e se ne deve tenere conto quando si interpreta una
CNN su spettrogrammi come se fosse una CNN su fotografie.

I rimedi restituiscono alla rete l'informazione sulla posizione in frequenza.
Il primo aggiunge all'ingresso un canale che contiene la coordinata della
banda (in visione la tecnica si chiama *CoordConv*); il secondo usa filtri che
cambiano con la banda, come la *frequency dynamic convolution*
{cite}`nam2022frequency`. Anche il transfer learning si applica allo stesso
modo che in visione: spesso si parte da una rete pre-addestrata su ImageNet e
la si rifinisce sugli spettrogrammi, replicando il canale grigio sui tre
canali RGB che la rete si aspetta in ingresso.

`````

C'è poi la forma della risposta, da cui dipende la scelta della funzione di
perdita. La domanda «che strumento sta suonando?» presuppone che la risposta
sia *una*: pianoforte *oppure* chitarra *oppure* violino, cioè classi che si
escludono a vicenda.

Una clip di dieci secondi registrata in una strada cittadina contiene invece,
tutti insieme, il traffico *e* una voce *e* un clacson *e* il vento, e
nell'audio ambientale la presenza di più suoni contemporanei è la regola. I
due problemi, la classificazione a etichetta singola e il *tagging*
multi-etichetta, sono diversi, e li conosce entrambi anche la visione
artificiale.

`````{tab} Elementare

«Di questi tre strumenti, quale senti?» è una domanda a crocetta unica: la
risposta è una sola, e le probabilità dei candidati si fanno concorrenza,
perché se una sale un'altra deve scendere. Diversa è la richiesta «segna
*tutti* i suoni presenti in questa registrazione», a cui si risponde come a
una lista da spuntare: il traffico, una voce e un cane possono essere presenti
contemporaneamente, senza togliersi spazio a vicenda. Il primo compito si
chiama classificazione a **etichetta singola**, il secondo **tagging
multi-etichetta**. Si può chiedere anche di più: oltre a *quali* suoni ci
sono, *quando* ciascuno inizia e finisce, come quando si mettono i sottotitoli
ai rumori di un film. Questo compito si chiama **rilevamento degli eventi
sonori**.

Il rilevamento, però, incontra una difficoltà: chi ha preparato gli esempi di
solito ha segnato soltanto che cosa c'è in ogni registrazione, e non quando
(«c'è un cane»). La macchina, invece, dà una risposta per ogni istante, e per
confrontarla con l'etichetta deve riassumere le sue risposte in una sola,
valida per l'intera registrazione. Dal modo in cui le riassume dipende se
impara a mettere i sottotitoli al posto giusto. Se guarda soltanto l'istante in
cui è più convinta, impara a riconoscere quell'istante e lascia senza
sottotitolo il resto dell'abbaiare; se fa la media di tutti gli istanti, si
convince che il cane abbai dappertutto. Funziona meglio una via di mezzo, che
dà più peso agli istanti di cui la macchina è già abbastanza convinta.

`````

`````{tab} Superiore

Nella classificazione a etichetta singola le classi sono mutuamente esclusive,
e si usano una softmax sulle $C$ classi (le stesse $C$ classi dell'apertura
del capitolo) e la cross-entropia, come in visione. La softmax normalizza le
uscite a somma 1, e in questo modo mette le alternative in competizione.

Nel tagging multi-etichetta, invece, ogni classe corrisponde a una domanda
sì/no indipendente dalle altre. La softmax si sostituisce con una sigmoide su
ciascuna delle $C$ uscite, e la rete si addestra con la binary cross-entropy
(BCE) sommata sulle classi:

$$
\hat{y}_c = \sigma(z_c) = \frac{1}{1 + e^{-z_c}},
\qquad
\mathcal{L} = -\sum_{c=1}^{C}\Big[\,y_c \log \hat{y}_c + (1-y_c)\log(1-\hat{y}_c)\,\Big],
$$

dove $z_c$ è il logit della classe $c$, $\hat{y}_c \in (0,1)$ la probabilità
*indipendente* che quel suono sia presente e $y_c \in \{0,1\}$ l'etichetta
vera. Non c'è alcun vincolo sulla somma, quindi più classi possono essere
«accese» insieme.

Il **rilevamento degli eventi sonori** (*sound event detection*) si spinge
oltre, e chiede una predizione per ogni istante: un tagging *frame per frame*,
con i confini temporali di ogni evento. È il compito centrale delle sfide
DCASE, la gara annuale sul rilevamento e la classificazione di scene ed eventi
acustici. Le predizioni si valutano confrontando gli intervalli predetti con
quelli veri, in due modi {cite}`mesaros2016metrics`. Nella valutazione per
segmenti il tempo si divide in tratti di un secondo, e in ciascun tratto si
contano le classi indovinate, quelle mancate e quelle in più. Nella valutazione
per eventi un evento predetto conta come giusto se il suo inizio cade vicino a
quello vero, entro una tolleranza detta *collar*. Per la Task 4 di DCASE 2021
la tolleranza è di 200 millisecondi sull'inizio, e la fine deve cadere entro
200 millisecondi o, se è di più, entro il 20% della durata dell'evento. Da
questi conteggi si ricavano l'F1 e il tasso d'errore, che valgono per una
soglia di decisione fissata. Il PSDS (*polyphonic sound detection score*)
considera invece tutte le soglie, e riassume in un numero solo come cresce la
frazione di eventi rilevati quando si accettano più falsi positivi
{cite}`bilen2020framework`.

Le etichette, però, si riferiscono quasi sempre alla clip e non al singolo
frame, cioè sono *deboli*. Il problema rientra quindi nell’**apprendimento a
istanze multiple** (*multiple instance learning*): la clip è un insieme
(*bag*) di frame, e l'etichetta dice soltanto se nell'insieme c'è almeno un
evento. Il modello produce allora probabilità per frame $\hat{y}_{c,t}$, una
funzione di *pooling* le riduce a una probabilità di clip $\hat{y}_c$, e su
quest'ultima si calcola la BCE rispetto all'etichetta $y_c$.

Wang e colleghi confrontano cinque funzioni di pooling
{cite}`wang2019comparison`: il massimo, $\hat{y}_c = \max_t \hat{y}_{c,t}$; la
media, $\hat{y}_c = \frac{1}{T}\sum_t
\hat{y}_{c,t}$; la *linear softmax*,
$\hat{y}_c = \sum_t \hat{y}_{c,t}^2 / \sum_t
\hat{y}_{c,t}$; la *exponential softmax*, $\hat{y}_c = \sum_t
\hat{y}_{c,t}\,e^{\hat{y}_{c,t}} / \sum_t e^{\hat{y}_{c,t}}$; e l'attenzione,
$\hat{y}_c = \sum_t w_{c,t}\,\hat{y}_{c,t} / \sum_t w_{c,t}$, con pesi $w_{c,t}$
appresi. Il massimo rispecchia la definizione (basta un frame con l'evento per
rendere positiva la clip), ma passa il gradiente a un frame solo e lascia
spenti gli altri frame dell'evento. La media, al contrario, distribuisce il
gradiente su tutti i frame, e sulle clip positive accende anche quelli in cui
l'evento non c'è. La linear softmax è una via di mezzo, e la sua derivata
mostra in che senso:

$$
\frac{\partial \hat{y}_c}{\partial \hat{y}_{c,t}}
= \frac{2\hat{y}_{c,t} - \hat{y}_c}{\sum_{t'} \hat{y}_{c,t'}},
$$

che è positiva soltanto per i frame la cui probabilità supera la metà della
probabilità di clip. Su una clip positiva la perdita spinge $\hat{y}_c$ verso
1, quindi il gradiente alza quei frame e abbassa gli altri. Le probabilità di
frame si polarizzano, ed è ciò che serve per localizzare gli eventi.
L'attenzione, invece, impara quali frame pesare, e sulle clip negative finisce
per dare peso ai frame a probabilità bassa: gli altri restano accesi e
diventano falsi positivi. Sulla Task 4 di DCASE 2017 (17 classi di veicoli e
segnali d'allarme) la linear softmax risulta la migliore delle cinque e
localizza gli eventi almeno quanto il massimo (tasso d'errore dell'84,3 %
contro l'84,7 %), mentre media, softmax esponenziale e attenzione superano il
100 % (il tasso può farlo, perché conta anche gli eventi inventati). Poiché il
modello non ha mai visto i confini temporali degli eventi, è la scelta del
pooling a decidere se quelli che produce sono affidabili.

`````

## I dati: AudioSet

Per la classificazione dei suoni in generale il dataset di riferimento è
AudioSet, pubblicato da Google nel 2017 {cite}`gemmeke2017audioset`. Contiene
oltre due milioni di clip da dieci secondi, contro le 2000 di ESC-50
{cite}`piczak2015esc` e le 8732 di UrbanSound8K {cite}`salamon2014dataset`,
due raccolte di suoni ambientali messe insieme a mano negli anni precedenti.
AudioSet ha quindi mille volte più clip della prima raccolta e circa
duecentoquaranta volte più della seconda, ma le sue etichette sono meno
precise.

`````{tab} Elementare

Due milioni di frammenti non si possono etichettare secondo per secondo. Per
questo ciascun frammento ha un'etichetta che dice *quali* suoni contiene,
scelti da un catalogo di centinaia di categorie, dal miagolio al motore diesel
al rumore della pioggia. È però un'etichetta sommaria: dice che in quei dieci
secondi *c'è* un cane, ma non in quale secondo abbaia. [Le etichette sono poco
precise, ma gli esempi sono tantissimi, e con le reti profonde questo
compromesso conviene quasi sempre]{.pt-matita}.

Le categorie del catalogo, però, non sono rappresentate in modo uniforme. La
musica e il parlato compaiono ovunque, mentre il verso di un uccello raro si
trova in un centinaio di frammenti su due milioni. Il modello si giudica
categoria per categoria, e alla fine si fa la media dei voti: per questo le
categorie quasi vuote pesano quanto la musica. Un modello bravissimo sulla
musica ma sordo alle centinaia di categorie rare prende un voto mediocre,
anche se ha ragione su quasi tutti i frammenti. La media per categoria serve
a non farsi ingannare dalle categorie affollate, e costringe il
modello a imparare anche quelle con pochi esempi.

`````

`````{tab} Superiore

L'articolo che presenta AudioSet {cite}`gemmeke2017audioset` descrive
un'ontologia di 632 categorie sonore organizzate in una gerarchia e una prima
raccolta di $1\,789\,621$ segmenti da 10 secondi. In seguito la raccolta
pubblicata è cresciuta rispetto a quella descritta nell'articolo, e la
versione che si scarica oggi conta $2\,084\,320$ clip su 527 categorie. Sono
queste ultime categorie a formare il benchmark di classificazione standard su
cui si confrontano i modelli, e quando si citano quei due numeri la fonte è la
pagina del dataset, non l'articolo. Le etichette sono **deboli** (*weak
labels*): indicano la presenza di un suono nella clip senza localizzarlo nel
tempo e, essendo multi-etichetta, si prestano naturalmente alla coppia
sigmoide + BCE.

La metrica di riferimento è la mean Average Precision (mAP), e non
l'accuratezza, che è inadatta a un problema multi-etichetta e sbilanciato. Per
la classe $c$ l'average precision scorre le soglie dalla più alta alla più
bassa e ne somma le precisioni, ciascuna pesata con l'aumento di richiamo che
si ottiene a quella soglia: $\mathrm{AP}_c = \sum_n (R_n - R_{n-1})\,P_n$, dove
$P_n$ e $R_n$ sono la precisione e il richiamo alla $n$-esima soglia, con $R_0
= 0$. La mAP è la media delle $\mathrm{AP}_c$ sulle $C$ classi, e va
massimizzata.

In generale, [un dataset grande e debolmente etichettato sposta il collo di
bottiglia dalla scarsità dei dati al rumore delle etichette e alla coda lunga
delle classi rare]{.pt-matita}. In questo regime la capacità del modello e il
pre-addestramento contano più della precisione di ogni singola annotazione.

C'è poi una complicazione pratica: AudioSet non distribuisce l'audio, ma gli
identificatori dei video di YouTube e gli intervalli da ritagliare. Ogni
gruppo di ricerca scarica i video per conto proprio, e alcuni video nel
frattempo sono stati rimossi, così l'insieme disponibile cambia da un gruppo
all'altro. Per questo due mAP pubblicate in articoli diversi sono davvero
confrontabili solo se le clip coincidono.

`````

## Quando l'attenzione arriva all'audio: l'AST

Fino al 2021 gli spettrogrammi si classificavano con reti convoluzionali, a
cui al più si aggiungeva uno strato di attenzione sopra l'ultimo strato
convoluzionale. In entrambi i casi l'architettura era costruita attorno ai
filtri convoluzionali, che scorrono sull'immagine cercando lo stesso motivo in
ogni posizione. L’**Audio Spectrogram Transformer** (AST) {cite}`gong2021ast`
elimina del tutto questi filtri: divide lo spettrogramma in tessere quadrate
(*patch*), le mette in fila e le passa a un Transformer
({numref}`fig-ast-tessere`).

```{figure} ../figures/ast-tessere.svg
:name: fig-ast-tessere
:alt: A sinistra uno spettrogramma stilizzato con un colpo secco, una banda verticale marcata, e la sua eco più tenue più avanti nel tempo, tagliato in tessere quadrate da una griglia. A destra le stesse tessere in fila come parole, con un arco che collega la tessera del colpo a quella dell'eco, lontane nella fila.
:width: 100%

Lo spettrogramma tagliato in tessere, e le tessere messe una dopo l'altra: il
colpo e la sua eco, lontani nel tempo, si guardano direttamente.
```

`````{tab} Elementare

Qui ritorna il procedimento con cui il Transformer ha imparato a guardare le
foto. L'immagine si taglia in tante tessere quadrate, che si mettono una dopo
l'altra come le parole di una frase; poi ogni tessera guarda tutte le altre e
decide quali le interessano. Questo «guardare le altre e scegliere» si chiama
attenzione, e lo abbiamo incontrato con il {doc}`Vision Transformer
</Transformers/multimodalita>`.

L'AST fa la stessa cosa sulla radiografia del suono, e in questo modo
può collegare, ad esempio, un colpo secco all'inizio con la sua eco un istante
dopo, anche se sulla lastra i due segni sono lontani. Non ci sono filtri che
scorrono, ma soltanto tessere che si guardano fra loro. Questi confronti
richiedono però molti calcoli: dieci secondi di suono diventano milleduecento
tessere e, poiché ognuna guarda tutte le altre, a ogni passaggio le coppie da
confrontare sono milleduecento per milleduecento, cioè quasi un milione e
mezzo.

Rinunciare ai filtri che scorrono ha anche un secondo svantaggio. I filtri
portavano con sé un'idea già pronta, cioè che conta ciò che sta vicino, e a
un modello che parte da un'idea del genere bastano meno esempi per imparare. Le
tessere non hanno quest'idea e devono ricavarla dai dati, quindi richiedono
molti più esempi: [addestrato da zero su pochi dati, un Transformer audio
resta indietro rispetto a una rete convoluzionale]{.pt-matita}. Il rimedio è
quello già visto per le reti convoluzionali: partire da una rete che ha già
guardato milioni di fotografie e adattarla agli spettrogrammi.

`````

`````{tab} Superiore

L'AST applica un Transformer in stile ViT direttamente allo spettrogramma
log-mel, senza alcuna convoluzione, e i suoi autori lo presentano come il
primo modello di classificazione audio puramente attentivo. Lo spettrogramma
si suddivide in tessere $16 \times 16$, parzialmente sovrapposte; ciascuna
tessera è proiettata linearmente in un embedding e trattata come un token, con
un *positional embedding* che ne codifica la posizione tempo–frequenza. Da lì
in poi la rete è la consueta pila di strati di *self-attention* del
{doc}`capitolo sui Transformer </Transformers/overview>`.

Il vantaggio è il campo recettivo globale fin dal primo strato: ogni tessera
può pesare qualunque altra, mentre una CNN allarga la propria vista solo
strato dopo strato. Lo svantaggio è il costo quadratico. Consideriamo $128$
bande e $1024$ frame (dieci secondi a passo di $10$ ms, con un breve
riempimento). Con tessere $16 \times 16$ e passo $10$ nei due assi, cioè
sovrapposte di $6$, le tessere sono $12 \times 101 = 1212$. La self-attention
ne confronta ogni coppia, circa un milione e mezzo di confronti per testa e per
strato, mentre un ViT su immagini $384 \times 384$ lavora su $576$ tessere.

Si noti che l'espressione «senza convoluzioni» vale per il corpo della rete:
nel codice degli autori la proiezione delle tessere sovrapposte è scritta come
una convoluzione $16 \times 16$ con passo $10$, che è la stessa operazione.

Sul benchmark AudioSet completo l'AST raggiunge una mAP di $0{,}459$ con un
singolo modello ($0{,}485$ con l'ensemble più grande), contro lo $0{,}444$
del miglior ibrido dell'epoca fra CNN e attenzione (PSLA), a parità di
protocollo, e lo $0{,}439$ delle reti convoluzionali pre-addestrate PANNs
{cite}`kong2020panns`. Sono risultati del 2021, superati in seguito anche
dalla strada auto-supervisionata della sezione
{doc}`Imparare dal suono senza etichette
</Audio/rappresentazioni-auto-supervisionate>`.

Come si è visto nella {doc}`sezione sul Vision Transformer
</Transformers/multimodalita>`, rinunciare alla convoluzione significa
rinunciare al suo *bias induttivo* di località, che la convoluzione fornisce
senza che la rete debba apprenderlo dai dati. Senza questo bias servono molti
più dati, oppure, come fa l'AST, il transfer dei pesi di un ViT pre-addestrato
su ImageNet, con gli embedding delle tessere e della posizione adattati dallo
spazio delle immagini a quello degli spettrogrammi. Un Transformer audio
addestrato da zero su pochi dati resta indietro rispetto a una CNN:
[l'attenzione conviene quando i dati (o il pre-addestramento)
abbondano]{.pt-matita}.

`````

## Un classificatore a soglie, scritto a mano

I classificatori descritti finora si addestrano su milioni di clip, con
schede grafiche (le GPU) che eseguono migliaia di calcoli in parallelo. L'idea
di fondo, cioè estrarre delle feature e poi decidere, si può però osservare
anche in forma minima: due misure per finestra e due soglie scelte a mano,
applicate a un segnale costruito apposta. Non c'è apprendimento, e le soglie
valgono per quel segnale. Non si calcola nemmeno uno spettrogramma (per
quello c'è la pipeline di {doc}`Dal suono alle
feature </Audio/dal-suono-alle-feature>`): dalla forma d'onda grezza si
ricavano, finestra per finestra, due caratteristiche elementari.

`````{tab} Elementare

Il suono non si analizza tutto in una volta. Lo si divide in fettine di
qualche centesimo di secondo, dette finestre, e in ciascuna fettina si
ripetono da capo le stesse misure.

Le misure sono due, entrambe molto semplici. La prima è l’**energia**: quanto
è «forte» il suono in quella finestra (grande quando l'onda oscilla ampia,
quasi zero nel silenzio). La seconda è quanto spesso l'onda attraversa lo
zero, cioè passa dal positivo al negativo o viceversa, e si chiama
**zero-crossing rate**, in sigla `zcr`. Non è un conteggio ma una frazione, e
per questo è sempre compresa fra 0 e 1: vale $0{,}5$ se metà delle coppie di
campioni vicini cambia segno, quasi $0$ se non cambia quasi mai. Un tono
basso e pieno oscilla lentamente e attraversa lo zero *poche* volte; un
sibilo, fatto di frequenze alte, lo attraversa *tantissime* volte. È la
differenza fra una «ooo» profonda e una «sss» sibilante.

Con queste due sole misure distinguiamo già tre situazioni, purché le si guardi
in un ordine preciso. Prima si guarda l'energia: se è quasi zero c'è silenzio,
e non serve chiedere altro. Se invece c'è del suono, si conta quante volte
l'onda attraversa lo zero: pochi attraversamenti indicano un tono, tantissimi
un rumore. Quest'ultima regola, però, vale soltanto finché il tono è grave e il
rumore è un fruscio pieno di frequenze alte. Un fischio molto acuto attraversa
lo zero tantissime volte anche lui, mentre un brontolio cupo, che pure è un
rumore, non lo attraversa quasi mai: gli attraversamenti dicono dove stanno le
frequenze del suono, e non se il suono è un tono o un rumore.

`````

`````{tab} Superiore

Su una finestra di $L$ campioni $x[0], \dots, x[L-1]$ definiamo l’energia a
breve termine come la potenza media, e lo zero-crossing rate come la frazione
di cambi di segno fra campioni adiacenti:

$$
E = \frac{1}{L}\sum_{n=0}^{L-1} x[n]^2,
\qquad
\mathrm{ZCR} = \frac{1}{2(L-1)}\sum_{n=1}^{L-1}\big|\,\mathrm{sgn}(x[n]) - \mathrm{sgn}(x[n-1])\,\big|,
$$

dove $\mathrm{sgn}(\cdot)$ è il segno del campione. L'energia distingue i
tratti sonori dal silenzio, mentre lo ZCR è un indicatore grezzo del
contenuto in frequenza. Per una sinusoide di frequenza $f$ campionata a $f_s$
i cambi di segno sono due per periodo, quindi $\mathrm{ZCR} \approx 2f/f_s$.
Per un rumore bianco gaussiano, in cui ogni coppia di campioni cambia segno
con probabilità $1/2$, si ha invece $\mathrm{ZCR} \approx 1/2$.

Si noti che lo ZCR misura *dove* si trova lo spettro, e non se il segnale è
tonale o rumoroso: un tono vicino alla frequenza di Nyquist ha ZCR vicino a
$1$, mentre un rumore con poca energia sopra qualche centinaio di hertz lo ha
vicino a $0$. Per separare toni e rumori in generale serve un'altra misura,
che consideri la forma dello spettro invece della sua posizione. Un esempio è
la *spectral flatness*, il rapporto fra la media geometrica e la media
aritmetica dello spettro di potenza: vale $1$ sullo spettro atteso di un
rumore bianco, circa $0{,}56$ sul periodogramma di una finestra sola, e tende
a $0$ per un tono.

Storicamente, energia e ZCR sono fra le prime feature usate per separare le
parti sonore del parlato, in cui le corde vocali vibrano, da quelle sorde: sono
un antenato rudimentale delle feature spettrali di {doc}`Dal suono alle
feature </Audio/dal-suono-alle-feature>`.

`````

Generiamo un segnale sintetico in tre parti e classifichiamo ogni finestra con
la regola a soglie, per vedere come le due misure, se si guarda prima l'energia
e poi lo zcr, separano le tre situazioni. Il tono è una sinusoide a 200
oscillazioni al secondo; il «silenzio» è un fruscio piccolissimo; il rumore è
una sequenza di valori estratti a caso, detta **rumore bianco**, che contiene
un po’ di tutte le frequenze. Il generatore di numeri casuali parte da un
valore fissato, in modo che chi esegue il codice ottenga esattamente gli
stessi numeri:

```python
import numpy as np

rng = np.random.default_rng(0)   # punto di partenza fissato: numeri sempre uguali
fs = 8000                        # frequenza di campionamento (Hz)
dur = 0.15                       # durata di ogni segmento (secondi)
n = int(fs * dur)                # campioni per segmento
t = np.arange(n) / fs

# Tre segmenti: un tono puro, del silenzio, del rumore
tono     = 1.0 * np.sin(2 * np.pi * 200 * t)        # sinusoide a 200 Hz
silenzio = 0.001 * rng.standard_normal(n)           # quasi-zero (fondo)
rumore   = 0.30 * rng.standard_normal(n)            # rumore bianco
segnale  = np.concatenate([tono, silenzio, rumore])

def energia(x):
    "Energia a breve termine: potenza media della finestra."
    return float(np.mean(x**2))

def zcr(x):
    "Zero-crossing rate: frazione di cambi di segno tra campioni adiacenti."
    return float(np.mean(np.abs(np.diff(np.sign(x)))) / 2)

L = 400  # finestra: 400 campioni che qui, a 8 kHz, fanno 50 ms
         # (nella prima sezione 400 campioni erano 25 ms perche' li' si
         #  misurava 16.000 volte al secondo invece di 8.000)
SOGLIA_E, SOGLIA_Z = 0.01, 0.20   # soglie di decisione

def classifica(e, z):
    if e < SOGLIA_E:              # poca energia: nessun suono
        return "silenzio"
    if z > SOGLIA_Z:              # tanti cambi di segno: rumore/sibilo
        return "rumore"
    return "tono"                 # energia alta, pochi cambi: tono/voce

print(f"{'finestra':>8} | {'energia':>9} | {'zcr':>6} | classe")
print("-" * 42)
for i in range(0, len(segnale) - L + 1, L):
    finestra = segnale[i:i+L]
    e, z = energia(finestra), zcr(finestra)
    print(f"{i//L:>8} | {e:>9.4f} | {z:>6.3f} | {classifica(e, z)}")
```

```text
finestra |   energia |    zcr | classe
------------------------------------------
       0 |    0.5000 |  0.049 | tono
       1 |    0.5000 |  0.048 | tono
       2 |    0.5000 |  0.048 | tono
       3 |    0.0000 |  0.516 | silenzio
       4 |    0.0000 |  0.514 | silenzio
       5 |    0.0000 |  0.486 | silenzio
       6 |    0.0920 |  0.471 | rumore
       7 |    0.1001 |  0.516 | rumore
       8 |    0.0909 |  0.509 | rumore
```

Il tono ha energia $0{,}5$, un valore che si può verificare a mano. L'onda
oscilla fra $-1$ e $1$, e per una sinusoide osservata per un numero intero di
periodi (qui dieci, in ogni finestra) la media dei quadrati è esattamente la
metà del quadrato del picco, cioè $0{,}5$. Questo vale per la sinusoide, ma
non per ogni oscillazione regolare: un'onda quadra che salta fra $-1$ e $1$ ha
media dei quadrati $1$, perché sta sempre sul picco. Per la stessa ragione si
dice che la tensione di casa è di 230 volt: 230 è la radice della media dei
quadrati, detta valore *efficace*, di una sinusoide che arriva a 325 volt di
picco, e infatti $325/\sqrt{2} \approx 230$.

Lo zcr del tono, invece, è bassissimo: $0{,}049$. Il tono del codice fa 200
oscillazioni al secondo e noi misuriamo 8.000 volte al secondo, quindi ogni
oscillazione è descritta da 40 campioni ($8000$ diviso $200$). Ogni
oscillazione, però, attraversa lo zero due volte, una salendo e una scendendo:
c'è quindi un attraversamento ogni 20 campioni, e $1$ diviso $20$ fa $0{,}05$,
cioè il valore della tabella, a meno di un piccolo effetto ai bordi della
finestra. Più il suono è acuto, più fitti sono gli attraversamenti, e in questo
consiste tutto il legame fra lo zcr e le frequenze.

Il silenzio ha energia praticamente nulla, e il suo zcr vale circa $0{,}5$,
quanto quello del rumore. La ragione sta nel modo in cui lo abbiamo
costruito: il nostro «silenzio» è anch'esso un rumore, soltanto trecento volte
più piccolo. In un fondo di questo tipo ogni minuscola oscillazione casuale
attraversa lo zero, come fanno le oscillazioni ampie del rumore vero, e per
questo contare gli attraversamenti non basta a distinguere il silenzio dal
rumore.

La regola funziona perché le due domande si pongono in un ordine preciso.
Prima si guarda l'energia, che esclude il silenzio; solo dopo si guarda lo
zcr, che a quel punto deve separare soltanto il tono dal rumore, e fra questi
due la differenza è enorme ($0{,}05$ contro $0{,}5$, dieci volte). Una regola
a soglie è quindi una sequenza di domande in un ordine fissato, e non un
elenco di condizioni: se si cambia l'ordine, la regola smette di funzionare.

Il successo della regola, però, dipende da come abbiamo costruito il segnale:
il tono è grave, e il rumore è bianco, cioè contiene frequenze distribuite su
tutto l'intervallo fino a 4.000 oscillazioni al secondo, metà degli 8.000
campioni al secondo. Basta cambiare queste due caratteristiche perché la regola
sbagli. Proviamo con un tono acuto, a 3.900 oscillazioni al secondo, vicino al
limite che si può rappresentare misurando 8.000 volte al secondo. Come rumore
cupo usiamo il **rumore browniano**, che si ottiene sommando passo dopo passo i
valori di un rumore bianco e che per questo sale e scende lentamente, come un
brontolio. Al rumore cupo diamo la stessa energia del rumore bianco di prima, e
applichiamo a tutti e due la stessa regola:

```python
# continua dal blocco precedente: stesse funzioni, stesse soglie
acuto = np.sin(2 * np.pi * 3900 * t[:L])           # tono a 3.900 Hz
cupo = np.cumsum(rng.standard_normal(L))           # rumore browniano
cupo = 0.3 * (cupo - cupo.mean()) / cupo.std()     # energia 0,09, come prima

print(f"{'segnale':>11} | {'energia':>9} | {'zcr':>6} | classe")
print("-" * 45)
for nome, x in [("tono acuto", acuto), ("rumore cupo", cupo)]:
    e, z = energia(x), zcr(x)
    print(f"{nome:>11} | {e:>9.4f} | {z:>6.3f} | {classifica(e, z)}")
```

```text
    segnale |   energia |    zcr | classe
---------------------------------------------
 tono acuto |    0.5000 |  0.976 | rumore
rumore cupo |    0.0900 |  0.018 | tono
```

La regola sbaglia tutte e due le volte. Il tono acuto cambia segno quasi a ogni
campione, come prevede il ragionamento fatto per il tono grave: con due
attraversamenti per oscillazione, 3.900 oscillazioni al secondo e 8.000
campioni al secondo si ottiene $2 \times 3900 / 8000 \approx 0{,}975$. Il
rumore cupo, pur avendo la stessa energia del rumore bianco, attraversa lo zero
di rado, con uno zcr ben sotto la soglia di $0{,}20$, e la regola lo classifica
come tono. [Lo zcr indica dove si trovano le frequenze di un suono, alte o
basse, mentre stabilire se il suono sia un tono o un rumore è un'altra
domanda]{.pt-matita}, e queste due misure non bastano per rispondere.

Con due numeri per finestra e due soglie, senza alcuna rete, la logica è già
quella dei modelli grandi: *estrarre feature che separano le classi, poi
decidere*. La differenza è che una rete convoluzionale o un AST imparano le
feature migliori, invece di riceverle scritte a mano.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Una volta trasformato il suono in una radiografia (lo spettrogramma),
  riconoscerlo è in gran parte un problema di immagini: la stessa rete che in
  una foto distingue un gatto da un cane distingue un vetro rotto da un
  clacson su una lastra sonora, e può perfino partire da ciò che ha già
  imparato sulle foto. C'è però un'avvertenza: sulla lastra una sagoma
  spostata a destra è lo stesso suono più tardi, mentre spostata in alto è un
  suono diverso, e la rete non conosce questa differenza, a meno che qualcuno
  non le scriva accanto l'altezza di ogni riga.
- Ci sono due domande diverse, e non vanno confuse. «Quale di questi suoni
  è?» è a crocetta unica, e le risposte si fanno concorrenza. «Quali suoni ci
  sono qui dentro?» è una lista da spuntare, e le risposte possono essere vere
  tutte insieme. Una terza domanda, più difficile, chiede anche *quando*
  ciascun suono comincia e finisce.
- AudioSet {cite}`gemmeke2017audioset` cambia le regole con la sua scala:
  due milioni di frammenti da dieci secondi, con etichette sommarie, che
  dicono che il cane c'è ma non in quale secondo abbaia. Quando la rete è
  grande, tanti esempi imprecisi battono quasi sempre pochi esempi perfetti.
- Le tessere funzionano anche sul suono: si taglia la lastra in quadretti, li
  si mette in fila e si lascia che ciascuno guardi tutti gli altri, anche
  quelli lontani. Questo metodo richiede molti più dati dei filtri che
  scorrono, e per questo di solito si parte da una rete già addestrata sulle
  immagini.
- Due misure molto semplici, quanto è forte il suono e quante volte l'onda
  attraversa lo zero, bastano a separare a mano silenzio, tono grave e
  fruscio, ma soltanto su un segnale costruito apposta. Un fischio acuto o un
  brontolio cupo le ingannano, perché gli attraversamenti dicono dove stanno
  le frequenze, e non se il suono è un tono o un rumore. L'idea è la stessa
  dei modelli grandi, che però ricavano le misure dai dati.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Una volta trasformato il suono in spettrogramma log-mel, riconoscerlo diventa
  in gran parte un problema di visione: una CNN 2D lo tratta come un'immagine a
  un canale, e il transfer learning da ImageNet si applica allo stesso modo in
  cui si applica alle fotografie. Il bias però va tenuto presente: sull'asse
  delle frequenze la condivisione dei pesi assume un'invarianza per traslazione
  che i dati non hanno.
- La classificazione a etichetta singola (una sola classe, softmax +
  cross-entropia) e il tagging multi-etichetta (più suoni insieme, sigmoide +
  BCE) sono problemi diversi. Il rilevamento degli eventi sonori aggiunge il
  *quando*, a partire da etichette deboli di clip, e il pooling che riduce i
  frame alla clip decide se la localizzazione è affidabile: la linear softmax
  funziona meglio della media e dell'attenzione.
- AudioSet {cite}`gemmeke2017audioset` cambia le regole con la sua scala:
  l'articolo definisce l'ontologia (632 categorie), e la raccolta pubblicata
  arriva a oltre 2 milioni di clip da 10 s su 527 classi di benchmark, con
  etichette *deboli*. La scala e il pre-addestramento contano più della
  precisione della singola annotazione, e la metrica di riferimento è la mAP.
- L’Audio Spectrogram Transformer {cite}`gong2021ast` applica un Transformer
  in stile ViT alle tessere dello spettrogramma, senza convoluzioni. Ottiene
  così un campo recettivo globale, ma richiede molti dati o il transfer da
  ImageNet.
- Su un segnale sintetico, energia e zero-crossing rate bastano a separare a
  mano silenzio, tono grave e rumore bianco. Fuori da queste ipotesi la regola
  cede, perché $\mathrm{ZCR} \approx 2f/f_s$ misura la posizione dello spettro
  e non la sua forma: un tono a 3,9 kHz finisce fra i rumori, un rumore
  browniano fra i toni. L'idea è quella dei modelli grandi, cioè feature che
  separano le classi e poi una decisione, con la differenza che i modelli
  grandi imparano le feature.
```

`````

Le reti che ricavano le feature dai dati imparano però da esempi che qualcuno
ha etichettato: per AudioSet ci sono voluti due milioni di clip ascoltate da
persone. Come farne a meno lo mostra la sezione {doc}`Imparare dal suono
senza etichette </Audio/rappresentazioni-auto-supervisionate>`.
