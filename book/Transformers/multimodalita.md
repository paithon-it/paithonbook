---
titolo_ricerca: "GPT, BERT e T5: le famiglie di Transformer"
descrizione: "Come il Transformer si è diviso in encoder e decoder: GPT, BERT e
  T5, poi Vision Transformer e AlphaFold 2, con vantaggi e sfide."
---
# Le famiglie di modelli, e oltre il testo

Il Transformer del 2017 era stato progettato per tradurre. La sua storia
successiva somiglia a quella del motore a scoppio, che nacque come motore fisso
per le officine e finì poi su carrozze, navi e aerei. Le sue due pile,
l'encoder che legge il testo e il decoder che lo scrive, sono state separate.
Ciascuna, usata da sola e ingrandita, ha dato origine a una famiglia di
modelli: da un lato quelli che rappresentano il testo per *capirlo*,
dall'altro quelli che lo *generano*. In seguito lo stesso meccanismo è stato
applicato alle immagini, e anche lì ha funzionato.

## GPT, BERT, T5: tre esercizi di pre-addestramento

Le famiglie sono tre: una per ciascuna pila e una per la coppia intera. I loro
capostipiti si distinguono soprattutto per l'esercizio che svolgono su
miliardi di frasi prima di essere messi al lavoro, cioè per l'obiettivo del
pre-addestramento. Il pre-addestramento è la fase generale da cui provengono i
modelli pronti da scaricare usati negli {doc}`esempi pratici <esempi>`.

Dall'esercizio scelto dipende se il modello che ne esce sa scrivere bene o
capire bene, e le sigle lo dichiarano. GPT sta per *Generative Pre-trained
Transformer*, un Transformer pre-addestrato che genera testo. BERT sta per
*Bidirectional Encoder Representations from Transformers*, le rappresentazioni
che un encoder costruisce guardando nelle due direzioni. T5 sta per
*Text-to-Text Transfer Transformer*, un Transformer che riscrive ogni compito
come testo in ingresso e testo in uscita.

```{figure} ../figures/bert-vs-gpt.svg
:name: fig-bert-vs-gpt
:alt: "Confronto fra due matrici di attenzione sulla stessa frase. In BERT l'attenzione è bidirezionale: ogni parola può guardare tutte le altre, prima e dopo di sé, e la matrice è piena. In GPT l'attenzione è causale: ogni parola vede solo sé stessa e quelle che la precedono, e la metà superiore della matrice è oscurata."
:width: 96%

Lo stesso blocco con due maschere diverse: cambiano le posizioni che ogni
parola può guardare, e da questa differenza discende tutto il resto.
```

La {numref}`fig-bert-vs-gpt` mostra la differenza essenziale fra i primi due
modelli: [lo stesso tipo di blocco, con due maschere diverse]{.pt-matita}.
BERT usa la self-attention bidirezionale, per cui la rappresentazione di ogni
parola dipende anche dalle parole che la seguono. È ciò che serve per
classificare una frase, per estrarne una risposta o per confrontarla con
un'altra. GPT usa invece la maschera causale: ogni parola vede solo sé
stessa e quelle che la precedono. Il suo esercizio è indovinare come continua
il testo, ed è così che impara a scrivere.

`````{tab} Elementare
Tre studenti si preparano allo stesso esame in tre modi diversi. GPT studia
coprendo con la mano il resto della pagina. Legge "Il gatto nero salta sul..."
e prova a indovinare la parola successiva; lo fa milioni di volte, e così
diventa bravissimo a *continuare* un testo, cioè a scrivere. Quando ChatGPT ti
risponde, alla base c'è proprio questo metodo, coprire e indovinare, ripetuto
su miliardi di esempi.

BERT studia con gli esercizi a buchi. Riceve "Il gatto ___ salta sul muro" e
indovina la parola mancante guardando sia ciò che sta prima del buco sia ciò
che sta dopo. Così diventa bravissimo a *capire* le frasi, e meno bravo a
scriverle.

T5 studia con buchi più lunghi: dalla frase non sparisce una parola sola ma un
pezzo intero, e al suo posto resta un segnaposto. Il compito è riscrivere i
pezzi tolti, ciascuno preceduto dal suo segnaposto. T5, inoltre, trasforma ogni
compito in un tema: scrive in cima al foglio "traduci:" oppure "riassumi:", e
qualunque sia la domanda la risposta è sempre un testo.

In quei milioni di ripetizioni nessuno dei tre si esercita sul compito che gli
verrà chiesto all'esame. Tutti e tre studiano la lingua, e si correggono da
soli: la risposta giusta è già scritta nella pagina, coperta dalla mano o
nascosta dal buco, e nessun insegnante ha dovuto prepararla. Il compito vero,
come tradurre una frase, riassumere una pagina o dire se una recensione è
entusiasta, arriva solo alla fine. Per impararlo basta pochissimo: qualche
esercizio già corretto, a volte soltanto le istruzioni scritte in cima al
foglio, senza nemmeno rimettersi a studiare.

Nel banco accanto siede un quarto studente, **ELECTRA**, che negli esercizi a
buchi vede uno spreco. Sparisce circa una parola su sette, e l'interrogazione
riguarda solo quella: le altre sei non contano per il voto. ELECTRA allora si
fa preparare le pagine da un compagno più piccolo, che invece di cancellare le
parole ne *sostituisce* qualcuna con un'altra plausibile. Sulle pagine così
preparate ELECTRA fa il controllore: parola per parola, dice se quella che
legge è l'originale o un'intrusa.

Su ogni parola la domanda è più semplice (sì o no, invece di indovinare una
parola fra decine di migliaia), ma ELECTRA non ne salta nessuna. Così, per
arrivare al livello dei compagni che fanno gli esercizi a buchi, gli basta meno
di un quarto delle loro ore di studio. Il compagno più piccolo, intanto, non
gioca contro di lui: fa i suoi esercizi a buchi come sempre, e se per caso
rimette la parola che c'era, quella conta come originale. Finito lo studio il
compagno torna a casa, e all'esame si presenta il controllore.
`````

`````{tab} Superiore
GPT {cite}`radford2018improving` (OpenAI, 2018) è un Transformer *decoder-only*
con maschera causale, addestrato come modello di linguaggio autoregressivo.
L'obiettivo è massimizzare la log-verosimiglianza $\sum_t \log p_\theta(x_t
\mid x_{t-k}, \dots, x_{t-1})$, dove $x_t$ è il token in posizione $t$ e $k$ la
lunghezza della finestra di contesto. La serie dei modelli GPT, sempre più
grandi, arriva fino a GPT-3 {cite}`brown2020language` (175 miliardi di
parametri), che mostra l’*in-context learning*: il modello si adatta a un
compito presentato nel prompt, con pochi esempi svolti (*few-shot*) oppure
soltanto descritto (*zero-shot*), senza aggiornare i pesi.

BERT {cite}`devlin2019bert` (Google, 2018) è un modello *encoder-only* e
bidirezionale, e il suo pre-addestramento combina due compiti. Il primo è il
*masked language modeling*: si estrae a caso il $15\%$ dei token, che il
modello deve predire; di quelli scelti, l’$80\%$ viene sostituito da `[MASK]`,
il $10\%$ da un token casuale, e il restante $10\%$ resta com'è. Il secondo è
la *next sentence prediction*, che consiste nel verificare se la seconda di due
frasi segua davvero la prima. I modelli successivi hanno abbandonato questo
secondo compito: RoBERTa lo elimina senza perdite sui compiti a valle, e anzi
ne ricava un piccolo miglioramento {cite}`liu2019roberta`. Dopo il
fine-tuning, BERT eccelle nei compiti di comprensione, come la classificazione
e l'estrazione di risposte.

T5 {cite}`raffel2020exploring` (Google, 2019) mantiene l'encoder-decoder
completo, e il suo obiettivo di pre-addestramento è un *denoising*. Si elimina
il 15% dei token, in spezzoni contigui lunghi in media tre token, e ogni
spezzone è sostituito da un solo *sentinel token*, diverso per ciascuno
spezzone della sequenza. Il bersaglio è la concatenazione degli spezzoni
eliminati, ciascuno preceduto dal sentinel che ne aveva preso il posto. Il
contributo da cui viene il nome riguarda però l'uso a valle: T5 riformula ogni
compito di NLP come *text-to-text*, e mostra che un solo formato copre la
traduzione, la sintesi e la classificazione.

I tre modelli hanno in comune lo schema: un pre-addestramento
auto-supervisionato su corpora enormi, in cui i bersagli si ricavano dal testo
stesso, seguito da un adattamento leggero al compito. È il *transfer learning*
già visto per le immagini, con una differenza: là il pre-addestramento era
supervisionato, e il segnale veniva dalle etichette di ImageNet.

**ELECTRA** {cite}`clark2020electra` affronta un'inefficienza del *masked
language modeling* (MLM): se si maschera il $15\%$ dei token, il segnale di
addestramento proviene solo da quel $15\%$. ELECTRA lo sostituisce con un
obiettivo diverso, la ***replaced token detection***. Un generatore piccolo,
che è un MLM ordinario, rimpiazza i token mascherati con campioni plausibili;
il discriminatore, che è ELECTRA, riceve la sequenza così corrotta e classifica
ogni posizione come originale o sostituita. Il segnale proviene quindi da tutta
la sequenza, e il compito binario è più economico della softmax sull'intero
vocabolario. A valle il generatore si scarta, e si rifinisce il
discriminatore.

Il guadagno misurato dagli autori riguarda interamente il calcolo. Su larga
scala ELECTRA raggiunge le prestazioni dei modelli mascherati dell'epoca con
cui è confrontato, usando meno di un quarto del calcolo impiegato per
addestrarli. La versione piccola, addestrata in quattro giorni su una sola GPU,
supera un modello autoregressivo che aveva richiesto un calcolo trenta volte
maggiore. Il merito è dunque dell'obiettivo, e non dell'architettura: la stessa
rete impara di più dalle stesse frasi, perché le si chiede una risposta su ogni
posizione invece che su una posizione ogni sette.

Gli autori stessi notano la somiglianza con una **GAN**, e il confronto è utile
soprattutto là dove l'analogia non regge. Il generatore non è addestrato a
ingannare il discriminatore, ma a massimizzare la verosimiglianza, come un
normale MLM; in ingresso non c'è un vettore di rumore; e quando il
generatore produce per caso il token giusto, quel token viene etichettato come
*originale* e non come falso. Il {doc}`capitolo sulle GAN </GAN/overview>`
mostrerà quanta parte dell'instabilità di quelle reti dipenda proprio
dall'elemento che qui manca: il generatore addestrato contro il discriminatore.
`````

```{figure} ../figures/t5-2019.svg
:name: fig-t5-text-to-text
:alt: "Quattro compiti diversi (traduzione, giudizio di accettabilità grammaticale, somiglianza fra due frasi e riassunto) entrano nello stesso modello scritti come testo, ciascuno preceduto da un prefisso che dice di quale compito si tratta; da tutti e quattro esce testo. Nessuna testa specializzata per compito compare nello schema."
:width: 100%

Un solo formato per tutti i compiti. Di solito a un modello si aggiunge in cima
una testa diversa per ogni compito, ad esempio una che assegna un voto e una
che sceglie fra due risposte. T5 non ne aggiunge nessuna: scrive il nome del
compito davanti alla frase, e la risposta esce come testo anche quando è un
voto o un'etichetta.
```

L'idea della {numref}`fig-t5-text-to-text` è semplice dal punto di vista
tecnico, e anticipa il modo in cui oggi si usano i modelli di linguaggio. Se
ogni compito si può scrivere come testo in ingresso e testo in uscita, per
cambiare compito non occorre cambiare il modello: basta cambiare il testo che
gli si presenta, cioè il prompt. Il prompt contiene le istruzioni e i dati
consegnati al modello prima che risponda. Può limitarsi alla consegna scritta a
parole, oppure includere anche due o tre esercizi già svolti, che mostrano al
modello che cosa gli si chiede.

Con GPT-3 si è scoperto che quei pochi esempi bastano a far eseguire un
compito, senza aggiornare i parametri: è l’*in-context learning*. GPT-2
{cite}`radford2019language` aveva già mostrato lo stesso principio in forma
rudimentale: se in coda a un articolo si aggiungeva «TL;DR:», la sigla con
cui in rete si introduce un riassunto, il modello lo riassumeva, e con alcune
coppie «frase inglese = frase francese» traduceva.

## Oltre il testo: Vision Transformer e modelli multimodali

Finora il Transformer ha elaborato parole, ma l'attenzione in sé non ha niente
di specifico per le parole: confronta fra loro dei vettori disposti in
sequenza. Qualunque dato si possa ridurre a una sequenza di vettori può quindi
essere elaborato con l'attenzione, e le immagini sono state fra i primi dati
trattati in questo modo. Nel 2018 l'Image Transformer {cite}`parmar2018image`
le generava un pixel dopo l'altro con l'attenzione. Nel 2020 il Vision
Transformer ha mostrato che un encoder Transformer puro, senza convoluzioni, è
competitivo con le reti convoluzionali nella classificazione di fotografie, a
condizione di essere pre-addestrato su una quantità sufficiente di dati.

```{figure} ../figures/vit-transformer-immagini.svg
:name: fig-vit
:alt: "Un'immagine viene divisa in una griglia di patch quadrate; le patch vengono messe in fila come una sequenza, proiettate in vettori e date in pasto a un encoder Transformer, la cui uscita produce la classe dell'immagine."
:width: 96%

Il Vision Transformer non introduce un meccanismo nuovo: divide l'immagine in
tessere quadrate (in inglese *patch*) e le tratta come le parole di una frase.
Da quel punto in poi il modello è lo stesso encoder usato per il testo.
```

Lo schema della {numref}`fig-vit`, che tratta l'immagine come una frase, ha
però uno svantaggio. Le reti convoluzionali del
{doc}`capitolo sul deep learning </DeepLearning/overview>` hanno filtri che
esaminano un piccolo tratto dell'immagine alla volta. In questo modo
incorporano nell'architettura due ipotesi sulle immagini: che i pixel vicini
siano legati fra loro, e che uno stesso motivo vada riconosciuto ovunque
compaia. Queste due ipotesi sono il loro *bias induttivo*. Nel Vision
Transformer, invece, le tessere sono messe in fila e l'attenzione le collega
tutte: [due tessere adiacenti e due lontanissime partono alla pari, e il
modello deve imparare dai dati la struttura dello spazio]{.pt-matita}.

`````{tab} Elementare
Per usare un Transformer su un'immagine si taglia la foto in tessere quadrate,
come un mosaico, e si mettono le tessere in fila come le parole di una frase.
Da quel momento il Transformer lavora come sul testo: per capire la tessera con
l'orecchio del gatto va a "guardare" anche quella con la coda, che sta
dall'altra parte della foto.

Questa libertà ha però un rovescio: nessuno ha detto al Transformer che due
posizioni confinanti abbiano qualcosa a che fare l'una con l'altra. Ogni
tessera porta scritta la posizione da cui viene, ma per lui la tessera accanto
a quella dell'orecchio e la tessera della coda sono alla stessa distanza. Deve
scoprire da solo, guardando fotografie, che i pixel vicini vanno insieme, e
gliene servono milioni. Se ha a disposizione solo una scatola di foto, e
nient'altro, il risultato è un po’ peggiore di quello del metodo che guarda un
pezzetto di foto alla volta. Quel metodo, infatti, ha la regola già scritta
dentro e non deve impararla. Con qualche accorgimento in più nello studio, come
rivedere le stesse foto ritoccate in tanti modi o farsi guidare da un compagno
che usa il metodo dei pezzetti, la distanza si colma.

I modelli **multimodali** fanno un passo in più: imparano testo e immagini
insieme, su milioni di fotografie, ciascuna accompagnata dalla sua didascalia.
Così puoi mostrare una foto e fare una domanda a parole, e la risposta arriva a
parole. È ciò che fa un assistente moderno quando gli carichi l'immagine di un
modulo e gli chiedi di spiegartelo.
`````

`````{tab} Superiore
Il Vision Transformer (ViT {cite}`dosovitskiy2021image`), già costruito riga
per riga nella {doc}`sezione sul replicare un
paper </PyTorch/replicare-un-paper>`, suddivide l'immagine in patch
(tipicamente $16 \times 16$ pixel), le proietta linearmente in embedding e le
tratta come token. In testa alla sequenza aggiunge un token di classe, e le
codifiche di posizione sono apprese in una dimensione sola. Queste codifiche
ricostruiscono da sole la topologia bidimensionale: le patch della stessa riga
o della stessa colonna finiscono per avere codifiche simili. Per questo motivo
le varianti progettate a mano in due dimensioni, o quelle relative, non offrono
vantaggi. Inoltre, già nei primi strati alcune teste coprono quasi tutta
l'immagine, mentre altre restano locali.

Privo del *bias induttivo* di località delle CNN, il ViT dell'articolo
originale è competitivo solo se pre-addestrato su dataset molto grandi
(ImageNet-21k, JFT-300M). La quantità di dati necessaria, tuttavia, dipende
dalle tecniche di addestramento: con una data augmentation aggressiva, la
regolarizzazione e la distillazione da una rete convoluzionale, DeiT
{cite}`touvron2021training` addestra lo stesso modello sul solo ImageNet-1k.
La località deve quindi entrare nel modello per una di queste vie:
dall'architettura, da una quantità maggiore di dati o dall'addestramento
(augmentation, distillazione da una CNN).

Fra i modelli multimodali, **CLIP** {cite}`radford2021learning` allinea in uno
spazio comune gli embedding di immagini e testi, con un addestramento
contrastivo su 400 milioni di coppie immagine-didascalia. Ogni immagine del
batch deve riconoscere la propria didascalia fra tutte quelle presenti, e ogni
didascalia la propria immagine. La {doc}`sezione sull'allineamento
di due spazi </VisioneLinguaggio/allineare-due-spazi>` ne costruisce
l'obiettivo.

I modelli generativi di immagini impiegano il Transformer in due modi
distinti. DALL·E {cite}`ramesh2021zero` è un Transformer autoregressivo da 12
miliardi di parametri, che genera i token dell'immagine dopo quelli del testo.
La diffusione latente di Stable Diffusion {cite}`rombach2022high`, invece, si
condiziona sul testo codificato da un encoder Transformer, attraverso la
cross-attention. Infine, modelli come GPT-4 (2023) accettano in ingresso testo
e immagini mescolati.
`````

Qualunque dato riducibile a una sequenza di token (le parole di una frase, le
tessere di una foto, gli spezzoni di un suono) si può dunque elaborare con
l'attenzione, ed è questa l'idea che lega tutto il discorso sui Transformer. Il
capitolo {doc}`visione e linguaggio </VisioneLinguaggio/overview>` spiega come
costruire un modello che vede e parla, e confronta tre strade con i rispettivi
costi. La prima tiene immagini e parole ciascuna nel proprio spazio, e addestra
il modello ad allineare i due spazi, così che le cose corrispondenti cadano
nello stesso punto. La seconda
innesta un encoder visivo su un modello di linguaggio già addestrato, e lascia
il comando al linguaggio. La terza dà a tessere e parole un unico vocabolario,
come se le tessere fossero le parole di una lingua in più.

## Fuori dal linguaggio: AlphaFold 2 e la forma delle proteine

Lo stesso meccanismo funziona anche lontano da testi, foto e suoni, e il caso
più noto viene da un campo che non ha niente a che fare con il linguaggio: la
biologia.

Le proteine sono le macchine molecolari di cui siamo fatti. Ciascuna nasce come
una catena di amminoacidi agganciati in fila, che appena formata si ripiega su
sé stessa in una forma tridimensionale precisa. Da quella forma dipende tutto
ciò che la proteina sa fare, e prevederla a partire dalla sola sequenza degli
amminoacidi era un problema aperto da mezzo secolo.

A fine novembre 2020 sono stati presentati i risultati della CASP14,
un'edizione della gara biennale in cui i programmi concorrenti si sfidano su
proteine la cui struttura, al momento delle previsioni, non è ancora pubblica.
In quell'edizione **AlphaFold 2** {cite}`jumper2021highly` ha predetto queste
forme con un'accuratezza confrontabile con quella delle misure di laboratorio,
nella maggior parte dei casi e per le proteine formate da una catena sola.

Le due riserve, «nella maggior parte dei casi» e «una catena sola», escludono
molto: le proteine formate da più catene incastrate fra loro, i tratti privi di
una forma stabile, le proteine che assumono forme diverse a seconda della
situazione, e l'effetto delle mutazioni. L'espressione «problema risolto», che
allora circolò molto, va letta tenendo presente questo elenco.

```{figure} ../figures/alphafold-2.svg
:name: fig-alphafold
:alt: "Catena di elaborazione di AlphaFold 2: dalla sequenza di amminoacidi e dall'allineamento multiplo di sequenze evolutivamente imparentate si passa all'Evoformer, che fa scambiare informazione fra la rappresentazione delle sequenze e quella delle coppie di residui; il modulo struttura converte infine il risultato in coordinate tridimensionali."
:width: 100%

I due ingressi contano quanto l'architettura. Oltre alla sequenza da ripiegare,
AlphaFold legge l'allineamento con le proteine imparentate: l'evoluzione ha già
compiuto milioni di esperimenti, e i loro esiti sono i dati.
```

L'attenzione serve soprattutto nel blocco centrale della
{numref}`fig-alphafold`. Gli amminoacidi della catena si chiamano **residui**
(*residues*), e il termine non ha alcun legame con la connessione residua delle
reti. Due residui lontanissimi lungo la catena possono trovarsi a contatto una
volta avvenuto il ripiegamento. I filtri delle reti per immagini faticano a
cogliere relazioni fra elementi così distanti, mentre [per l'attenzione
ogni coppia dista un passo]{.pt-matita}.

`````{tab} Elementare

Una proteina somiglia a una collana di perline di venti colori, agganciate in
un ordine preciso. I venti colori sono i venti tipi di amminoacido, gli
elementi di cui è fatta la catena. Se la lasci cadere, la collana si annoda su
sé stessa sempre allo stesso modo, e il problema era prevedere la forma di quel
nodo a partire dal solo ordine delle perline.

L'evoluzione ha lasciato una traccia da seguire. Se si confronta la stessa
proteina in migliaia di specie diverse, si scopre che certe posizioni della
catena cambiano *in coppia*: quando una cambia, cambia anche l'altra. Il motivo
è che quelle due posizioni si toccano, una volta che la collana si è annodata.
Se ne muta una sola, i due pezzi non combaciano più, la proteina funziona
peggio, e nel corso delle generazioni quella variante scompare. Questo cambiare
insieme, detto **co-evoluzione**, è quindi una traccia indiretta della
vicinanza fisica.

AlphaFold legge questa traccia tenendo due fogli aperti sul tavolo. Sul primo
c'è la stessa proteina come è scritta in migliaia di specie, una riga per
specie. Sul secondo c'è una casella per ogni coppia di perline, e dentro ogni
casella un numero che dice quanto si crede che quelle due perline finiscano
per toccarsi. I due fogli si correggono a vicenda: ciò che si nota
leggendo le righe cambia i numeri nelle caselle, e i numeri nelle caselle fanno
rileggere le righe con occhi diversi. Arrivati in fondo si ricomincia da capo
con i fogli già in parte riempiti, e lo si fa più di una volta.

Le caselle, però, non sono indipendenti fra loro. Se la perlina 3 sta a due
centimetri dalla 40, e la 40 sta a tre centimetri dalla 91, fra la 3 e la 91
non ci possono essere sei centimetri, ma al massimo cinque. È una regola che si
vede solo guardando tre perline alla volta, mai due, e per questo la casella
di una coppia viene aggiornata leggendo le altre due caselle del triangolo.
Nessuno ha vietato al programma di scrivere sei: gli si è dato il modo di
accorgersi dell'errore, e il programma impara a rispettare
la regola a forza di esempi, come impara tutto il resto.

Alla fine il programma restituisce le coordinate di ogni perlina nello spazio
e, accanto a ciascuna, un voto da zero a cento, che dice quanto si fida di quel
pezzo della risposta. Sopra novanta, di solito, la previsione è
giusta anche nei dettagli; dove il voto resta basso per un tratto lungo, spesso
quel tratto non ha davvero una forma fissa.

Tutto questo dipende dalle proteine parenti. Per una proteina rara, che esiste
in poche specie, le parenti da confrontare sono poche: con meno di una trentina
di righe nel primo foglio la traccia quasi non c'è, e la previsione peggiora
parecchio. Oltre il centinaio di righe, invece, aggiungerne altre cambia poco.

`````

`````{tab} Superiore

Il sistema opera su due rappresentazioni, che si scambiano informazione
all'interno dell’**Evoformer**, una pila di blocchi in cui l'attenzione si
alterna ad aggiornamenti moltiplicativi sui triangoli:

- l’**allineamento multiplo di sequenze** (*multiple sequence alignment*, MSA),
  che riporta la stessa proteina in molte specie e da cui emerge il segnale di
  co-evoluzione;
- la **rappresentazione di coppia**, una matrice indicizzata sulle coppie di
  residui $(i,j)$, che si può leggere come un grafo i cui nodi sono i residui
  della catena e il cui arco fra $i$ e $j$ porta un vettore di caratteristiche.

A ogni blocco le due rappresentazioni si aggiornano a vicenda: ciò che emerge
dall'MSA raffina le coppie, e viceversa. Sulla rappresentazione di coppia
agisce la **triangle attention**, che aggiorna la coppia $(i,j)$ considerando i
cammini che passano per un terzo residuo $k$. Il suo scopo è rendere
esprimibile un vincolo che l'attenzione ordinaria non vede: le distanze devono
rispettare la disuguaglianza triangolare, perché sono distanze in uno spazio
fisico e non affinità arbitrarie. L'architettura non impone il vincolo né lo
garantisce: lo rende rappresentabile, facendo dipendere ogni arco dagli altri
due lati del triangolo, e la rete impara dai dati a rispettarlo.

Il **modulo di struttura** finale produce le coordinate atomiche trattando ogni
residuo come un sistema di riferimento rigido. L'intero procedimento viene poi
ripetuto più volte (*recycling*): l'uscita rientra come ingresso, e a ogni
passaggio la struttura si affina.

Da questo impianto derivano due conseguenze. La prima è che il modello stima la
propria confidenza con il pLDDT (*predicted local distance difference test*),
un valore da 0 a 100 per ogni residuo, che indica quanto la previsione
concorderebbe in quel punto con la struttura sperimentale. Si tratta di una
stima dell'lDDT-Cα. Sopra 90 la previsione è considerata molto accurata, e
sopra 70 lo scheletro della catena è in genere corretto. Le regioni lunghe
sotto 50, invece, vanno lette come previsione di disordine più che come
struttura {cite}`tunyasuvunakool2021highly`: è uno dei rari casi in cui
l'incertezza dichiarata da un modello ha un significato fisico.

La seconda conseguenza è che il metodo, poiché dipende dall'MSA, è più debole
dove l'allineamento è povero. Jumper e colleghi osservano che l'accuratezza
cala sensibilmente quando la profondità mediana dell'allineamento scende sotto
una trentina di sequenze, come accade per le proteine orfane, che hanno poche
sequenze omologhe. Oltre un centinaio di sequenze, invece, i miglioramenti sono
piccoli.

Il database pubblico costruito in seguito con AlphaFold copre la quasi totalità
di UniProt, cioè praticamente ogni sequenza proteica catalogata. Restano
escluse le catene troppo corte o troppo lunghe, quelle con amminoacidi non
standard e le proteine virali. Nel giro di due anni la predizione della
struttura è passata da problema di ricerca a servizio di consultazione.

`````

## Vantaggi e sfide

I vantaggi del Transformer sono noti: ogni posizione raggiunge ogni altra in un
solo passo, l'addestramento si distribuisce fra migliaia di processori, e una
sola architettura si applica al testo, alle immagini e all'audio. Le sfide sono
altrettanto concrete, e si aggiungono al costo quadratico già discusso nel
{doc}`confronto con i modelli precedenti <confronti>`:

- Risorse: addestrare un grande modello richiede da centinaia a decine di
  migliaia di acceleratori, che lavorano insieme per settimane o mesi, con i
  relativi consumi elettrici. La versione più grande di Llama 3, ad esempio, ha
  richiesto fino a sedicimila schede grafiche {cite}`grattafiori2024llama3`.
  Anche solo *eseguire* il modello può richiedere macchine fuori dalla portata
  di un piccolo laboratorio.
- Dati: i *corpora* da miliardi di parole contengono errori, stereotipi e
  contenuti tossici, e i modelli li assorbono. Se ad esempio in quei testi le
  infermiere sono sempre donne e gli ingegneri sempre uomini, il modello impara
  quella regola come impara la grammatica, e un bias dei dati diventa un bias
  del modello.
- Affidabilità: un modello autoregressivo assegna una probabilità a ogni
  possibile continuazione e poi ne genera una, e [il suo obiettivo premia la
  plausibilità del testo, non la verità]{.pt-matita}. Le "allucinazioni"
  (risposte fluenti ma sbagliate) sono quindi una conseguenza dell'obiettivo,
  come già mostrato nella {doc}`matematica di un modello
  linguistico </Matematica/matematica-llm>`. Per i fatti arbitrari, cioè quelli
  la cui verità non si può ricavare dai dati di addestramento, un modello
  pre-addestrato e ben calibrato sbaglia con una frequenza che, a meno di
  termini piccoli, non scende sotto la quota dei fatti che nei dati compaiono
  una volta sola {cite}`kalai2024calibrated`. Ridurre questi errori è compito
  del post-training.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- I tre modi di studiare preparano a tre mestieri diversi. GPT copre la pagina
  con la mano e indovina la parola successiva, e diventa bravo a scrivere. BERT
  fa gli esercizi a buchi guardando prima e dopo il buco, e diventa bravo a
  capire. T5 riscrive i pezzi di frase che gli sono stati tolti, e trasforma
  ogni compito in un tema, con il nome del compito in cima al foglio.
- Il metodo è sempre lo stesso: prima si studia moltissimo da soli, su enormi
  quantità di testo e senza un insegnante che corregga; poi ci si adatta al
  compito che serve, con pochi esempi o solo con le istruzioni scritte in
  cima al foglio (il *prompt*).
- ELECTRA cambia l'esercizio e lascia com'è l'architettura: invece di
  indovinare una parola su sette, controlla tutte le parole, e a parità di
  fatica impara molto di più.
- Un'immagine entra nello stesso meccanismo se la si taglia in tessere e si
  mettono le tessere in fila come parole; su questa base un modello può
  guardare una foto e rispondere a parole. Questa comodità richiede però molti
  esempi: il modello deve imparare da milioni di fotografie che due tessere
  vicine sono legate fra loro. Quando le foto sono poche, senza accorgimenti
  nello studio, il metodo che guarda un pezzetto alla volta resta un po’
  avanti.
- Lo stesso meccanismo che pesa le parole di una frase pesa anche le coppie di
  amminoacidi di una proteina. AlphaFold prevede come la catena si ripiega
  leggendo la stessa proteina in migliaia di specie: le posizioni che cambiano
  in coppia sono quelle che si toccano. Dove le proteine parenti sono poche la
  traccia quasi non c'è, e la previsione peggiora.
- I limiti contano quanto i pregi: questi modelli costano moltissimo da
  addestrare, assorbono i pregiudizi dei testi su cui hanno studiato, e
  scrivono con la stessa sicurezza cose vere e cose inventate.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- GPT è decoder-only, predice il token successivo ed è forte nella generazione;
  BERT è encoder-only e bidirezionale, ed è forte nella comprensione; T5 è
  encoder-decoder, si pre-addestra con un denoising a spezzoni e riscrive ogni
  compito come text-to-text.
- Lo schema comune è un pre-addestramento auto-supervisionato su corpora
  enormi, seguito da un adattamento (fine-tuning o prompt).
- ELECTRA mostra che l'obiettivo conta quanto l'architettura. Se si
  sostituiscono alcuni token e si chiede alla rete di dire, per ogni posizione,
  se il token è originale o sostituito, il segnale arriva da tutta la sequenza
  invece che dal solo $15\%$ mascherato, e a parità di calcolo la rete impara
  molto di più.
- ViT tratta l'immagine come una sequenza di patch $16\times16$, e deve
  ricavare dai dati la località che le CNN hanno già nell'architettura; i
  modelli multimodali (CLIP, GPT-4) allineano testo e immagini.
- Nell'Evoformer di AlphaFold 2 l'MSA e la rappresentazione di coppia si
  aggiornano a vicenda, e la *triangle attention* rende esprimibile, ma non
  obbligatoria, la disuguaglianza triangolare sulle distanze. Il modello stima
  la propria confidenza (pLDDT, da 0 a 100 per residuo) e dipende dall'MSA, per
  cui è più debole dove l'allineamento è povero, sotto una trentina di
  sequenze.
- I costi computazionali, i bias nei dati e le allucinazioni derivano dalla
  scala e dall'obiettivo, e vanno considerati quanto i vantaggi.
```
`````

Dalle immagini e dalle proteine si torna ora al testo, con una domanda nuova:
che cosa succede quando lo stesso modello impara cento lingue insieme? È il
seguito della storia della traduzione, che riprende nella {doc}`sezione sui
modelli multilingue <multilingua>`.
