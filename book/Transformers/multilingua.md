---
titolo_ricerca: "Modelli multilingue: una rete per cento lingue"
descrizione: "Come un solo Transformer impara molte lingue insieme: il
  vocabolario condiviso, l'allineamento tra lingue e il prezzo che si paga a
  coprirne tante."
---
# Una rete, cento lingue

Nel 2016 GNMT, il traduttore neurale di Google descritto nella {doc}`sezione
sulla traduzione con le reti </NaturalLanguageProcessing/seq2seq-traduzione>`,
usa ancora reti ricorrenti e un modello distinto per ogni coppia di lingue.
Ciascun modello è addestrato sui *corpora paralleli* della propria coppia, cioè
su grandi raccolte di testi che una persona ha già tradotto, frase per frase.
Pochi mesi dopo lo stesso gruppo prova un'alternativa che in apparenza serve
soltanto a risparmiare lavoro: al posto di decine di modelli ne addestra uno
solo, con la stessa architettura, su tutte le coppie insieme. Un'etichetta in
testa alla frase indica la lingua in cui si vuole la traduzione, ed è un
*token* come tutti gli altri: ad esempio, `<2es>` davanti a
una frase significa «traducila in spagnolo».

Il risparmio c'è, ma porta con sé un effetto che nessuno aveva previsto. Il
modello aveva visto il portoghese e lo spagnolo soltanto in coppia con
l'inglese, mai tradotti l'uno nell'altro. Messo alla prova direttamente dal
portoghese allo spagnolo, traduce con 24,8 punti di BLEU, contro i 31,5 di un
modello addestrato apposta su quella coppia {cite}`johnson2017google`: un
risultato inferiore, ma ottenuto senza aver mai visto un solo esempio di quella
traduzione. Gli autori parlano, con prudenza, di qualcosa che somiglia a una
**interlingua**: una rappresentazione interna in cui il significato di una frase
finisce più o meno nello stesso punto, in qualunque lingua la frase sia scritta.

Quella prudenza è giustificata ancora oggi, perché non è del tutto chiaro come
mai una rete addestrata su molte lingue finisca per allinearle, cioè per dare
rappresentazioni vicine alle frasi che dicono la stessa cosa in lingue diverse.
La questione conta soprattutto per chi lavora in una lingua diversa
dall'inglese: per quella lingua, una parte delle capacità del modello viene da
ciò che ha imparato su una lingua ricca di dati, e che trasferisce all'altra.

## Un vocabolario per tutte

Il modo più economico di costruire un modello multilingue non richiede niente
di speciale, ed è quello seguito da **mBERT**, il BERT multilingue del 2018: il
modello ha la stessa architettura di BERT e lo stesso compito di addestramento,
ma impara su testi di più di cento lingue.

`````{tab} Elementare

Le Wikipedia di cento lingue finiscono tutte in un unico pentolone, mescolate
fra loro. Dal pentolone si pesca una frase alla volta, con qualche parola
coperta, e il modello deve indovinare quale parola c'è sotto. È l'esercizio a
buchi di BERT, e cambia soltanto il contenuto del pentolone. Nessuno dice al
modello in quale lingua è scritta la frase, nessuno gli dà l'elenco delle lingue
e nessuno gli mostra mai una traduzione. Una volta esce una frase in italiano,
un'altra in turco, un'altra ancora in coreano, e il compito resta sempre lo
stesso.

Prima di cominciare, però, bisogna preparare la scatola dei mattoncini. I pezzi
ammessi (i *token*) si scelgono all'inizio, una volta per tutte, contando
quali frammenti di parola compaiono più spesso nei testi. Qui le frequenze si
contano su cento lingue insieme invece che su una sola, e ne esce un'unica
scatola per tutte: circa centoventimila pezzi, fra i quali deve trovare posto
anche il curdo.

Restano da stabilire le dosi. Ogni mestolata è un **turno** e contiene una
lingua sola, e i turni sono miliardi. Se le mestolate seguissero la quantità di
testo che esiste in ciascuna lingua, l'inglese sommergerebbe tutte le altre: la
sua Wikipedia è centinaia di volte più grande di quella in curdo, e in miliardi
di mestolate il curdo non verrebbe pescato quasi mai. [Per questo le dosi si
alterano di proposito, ma in modo controllato: si aggiungono turni alle lingue
piccole e se ne tolgono alle grandi]{.pt-matita}. Di quanto alterarle lo decide
una manopola, che regola quanto appiattire le proporzioni. Girata fino in fondo,
la manopola dà a ogni lingua lo stesso numero di turni, e il curdo ne riceve
quanti l'inglese; lasciata ferma, dà a ogni lingua i turni che le spettano in
base ai suoi testi. In pratica la si regola su una posizione intermedia.

Su quale debba essere questa posizione non c'è accordo. Prendi un pentolone con
due sole lingue e cento frasi in tutto, novantanove inglesi e una curda. mBERT,
il primo modello costruito in questo modo, che legge centoquattro Wikipedia,
gira la manopola di poco: il rapporto di novantanove a uno diventa di novantasei
a quattro, e la lingua piccola viene pescata quasi quattro volte più spesso di
quanto le spetterebbe. I modelli venuti dopo, più attenti alle lingue rare,
girano la manopola molto più a fondo e arrivano a ottanta contro venti, cioè
pescano la lingua piccola venti volte tanto.

La manopola decide anche che cosa entra nella scatola, perché i frammenti di
parola si contano con le stesse dosi. Se il curdo compare abbastanza spesso,
riceve pezzi di parola sensati; se compare poco, deve accontentarsi delle
lettere sciolte. Ogni turno concesso a una lingua rara, però, viene tolto a una
lingua comune, ed è su questo che si discute.

`````

`````{tab} Superiore

mBERT ha l'architettura di BERT {cite}`devlin2019bert` e ne riprende l'obiettivo
principale, il *masked language modeling*, che consiste nel mascherare circa il
15% dei token e nel predirli. Cambiano soltanto i dati, cioè le Wikipedia di 104
lingue, e il vocabolario, un unico WordPiece da circa 120 000 token condiviso
fra tutte le lingue. Non c'è dunque alcun identificativo della lingua in
ingresso, né un corpus parallelo, né un termine della perdita che chieda di
allineare qualcosa. La perdita, che indichiamo con $\mathcal{L}_{\text{mMLM}}$
per distinguerla da quella monolingue, ha la stessa forma:

$$
\mathcal{L}_{\text{mMLM}} = -\sum_{i \in \mathcal{M}_x} \log P\big(x_i \mid x_{\setminus \mathcal{M}_x}\big),
$$

dove $\mathcal{M}_x$ è l'insieme delle posizioni mascherate e $x_{\setminus
\mathcal{M}_x}$ è la sequenza con i token mascherati. Rispetto al caso
monolingue cambia il flusso su cui la funzione è calcolata: testi di lingue
diverse, mescolati senza dichiararne la lingua.

Lo squilibrio fra le lingue si corregge con un **ricampionamento a smorzamento
esponenziale**. Se la lingua $i$ costituisce una frazione $p_i$ del corpus
totale, la si campiona non in proporzione a questa frazione, ma con probabilità

$$
q_i = \frac{p_i^{\,\alpha}}{\sum_j p_j^{\,\alpha}}, \qquad 0 < \alpha \le 1 .
$$

Con $\alpha = 1$ nulla cambia; [più $\alpha$ scende, più la distribuzione si
appiattisce verso l'uniforme]{.pt-matita}. Il valore dell'esponente cambia da
un modello all'altro: mBERT usa $\alpha = 0{,}7$ (il README multilingue
ufficiale lo chiama $S$), XLM {cite}`lample2019cross` usa $\alpha = 0{,}5$ e
XLM-R {cite}`conneau2020unsupervised` $\alpha = 0{,}3$. Consideriamo ad esempio
due lingue che compaiono nei dati al $99\%$ e all’$1\%$. L’$\alpha$ di mBERT
porta le quote al $96\%$ e al $4\%$, sovracampionando la lingua piccola di
quasi quattro volte; il valore di XLM-R le porta all’$80\%$ e al $20\%$, e
moltiplica per venti la presenza della lingua piccola.

Lo stesso campionamento governa il vocabolario condiviso, perché le frequenze
delle sotto-parole si contano sul corpus ricampionato: le lingue con pochi dati,
sovracampionate, ricevono sotto-parole più lunghe invece di singoli caratteri,
secondo il compromesso discusso nella {doc}`sezione sui tokenizzatori
</NaturalLanguageProcessing/tokenizzatori>`. Ogni quota assegnata a una lingua
rara, però, viene sottratta a una lingua comune.

Il compromesso ha un effetto su ogni frase: dove il vocabolario condiviso
riserva meno sotto-parole a una lingua, cresce la *fertilità* (*fertility*),
cioè il numero medio di token prodotti per ogni parola del testo, e lo stesso
contenuto occupa più token. Su testi paralleli, il rapporto fra le lunghezze in
token di due traduzioni della stessa frase, che Petrov e colleghi chiamano
*sovrapprezzo* (*premium*), arriva fino a quindici volte
{cite}`petrov2023language`.
Ne seguono più calcolo, meno testo nella finestra di contesto e, dove l'uso del
modello si paga a token, una tariffa più alta per dire la stessa cosa. Rust e
colleghi {cite}`rust2021good`, che usano la fertilità per valutare i
tokenizzatori, mostrano inoltre che, a parità di dati, sostituire il
tokenizzatore multilingue con uno monolingue migliora il modello sulla lingua
di quest'ultimo in quasi tutti i compiti e le lingue che esaminano.

`````

## L'allineamento che nessuno ha chiesto

Nell'addestramento di mBERT nulla chiede al modello di avvicinare una frase alla
sua traduzione: nessuno gli mostra mai «il gatto nero salta sul muro» accanto a
«the black cat jumps on the wall». [Eppure, alla fine dell'addestramento, le due
frasi hanno rappresentazioni vicine]{.pt-matita}.

Dentro il modello ogni frase diventa un vettore: in mBERT è la media dei vettori
dei suoi token a un dato strato, 768 numeri in tutto. Quei numeri sono le
coordinate di un punto: due numeri individuano un punto su un foglio, tre
un punto nello spazio, settecentosessantotto un punto in uno spazio che non si
può disegnare, ma su cui si ragiona allo stesso modo. Questo spazio si può
leggere come una mappa del significato, perché ne ha la proprietà essenziale:
frasi con significato simile finiscono in punti vicini. Anche «il gatto nero
salta sul muro» e «the black cat jumps on the wall» cadono in regioni vicine,
benché nessuno abbia mai detto al modello che sono scritte in due lingue.

Questa vicinanza va però precisata: le regioni occupate da due lingue sono
affiancate e parallele, invece che sovrapposte, e fra l'una e l'altra c'è uno
spostamento. Pires e colleghi {cite}`pires2019multilingual` lo misurano nel modo
più semplice. Prendono cinquemila frasi inglesi, ciascuna accompagnata dalla sua
traduzione tedesca, calcolano per ogni coppia lo scarto fra le due frasi sulla
mappa e ne fanno la media. Sommato al vettore di una frase inglese, questo
scarto medio la porta molto vicino alla sua traduzione: in tutti gli strati
tranne i primi, per più della metà delle coppie la frase tedesca più vicina fra
le cinquemila è proprio quella corretta. Lo spostamento dipende quindi in gran
parte dalla coppia di lingue e poco dalla singola frase: le due lingue occupano
due copie della stessa mappa, una accanto all'altra.

Si potrebbe pensare che questo spostamento impedisca il trasferimento da una
lingua all'altra, e invece non lo impedisce. Supponiamo che un classificatore
impari a riconoscere una proprietà delle frasi inglesi guardando dove cadono
sulla mappa: ad esempio, a dire se una recensione è arrabbiata, imparando che
le recensioni arrabbiate stanno in una certa parte della regione inglese. Lo
stesso classificatore funziona anche sulle frasi italiane, benché non ne abbia
mai vista una e benché nessuno ne compensi lo spostamento.

Una spiegazione possibile, che nessuno dei lavori citati dimostra, sta nella
direzione di questo spostamento: porta tutte le frasi italiane dalla stessa
parte e le fa scivolare lungo il confine che separa le recensioni arrabbiate da
quelle entusiaste, senza portarle dall'altra parte. Per questo il confine
imparato in inglese, sovrapposto alla regione italiana, cade ancora al posto
giusto. Non vi cade però alla perfezione: il trasferimento funziona bene, ma
con qualche calo, e quanto si perda dipende dalle due lingue e va misurato.

`````{tab} Elementare

Perché le lingue finiscono allineate senza che nessuno lo chieda? L'ipotesi più
naturale è che il merito sia dei pezzi che le lingue hanno in comune.
L'italiano e l'inglese condividono i numeri, i nomi propri, parole come
«computer» e terminazioni che si somigliano, come «-zione» e «-tion». Il modello
userebbe quei pezzi comuni come un ponteggio, e a partire da lì costruirebbe
tutto il resto.

L'ipotesi è ragionevole, e in effetti fra le lingue che condividono più pezzi il
trasferimento riesce meglio. Quando però qualcuno l'ha messa alla prova
azzerando di proposito i pezzi in comune (rinominando i pezzi di una lingua in
modo che non ne condivida più nemmeno uno con l'altra), il trasferimento è
calato appena. Il ponteggio, evidentemente, era un altro.

Un'altra prova parte dal capo opposto: invece di togliere i pezzi in comune fra
due lingue, si prende un modello che ha letto soltanto testi inglesi. Lo si
congela, cioè lo si tiene fermo, tutto tranne il primo passaggio: la tabella
che trasforma i mattoncini in numeri.
Quella tabella si rifà da capo con i mattoncini di una lingua nuova, mentre il
modello ripete gli esercizi a buchi in quella lingua. Il trasferimento avviene
lo stesso. Ne segue che la parte specifica di una lingua sta all'ingresso,
mentre ciò che passa da una lingua all'altra è tutto il resto, che nessuno ha
toccato.

Se il merito non è dei pezzi in comune, resta un'altra spiegazione, meno
intuitiva e più affascinante. Il modello ha una capacità limitata e cento lingue
da imparare, e il modo più economico di riuscirci è accorgersi che le lingue si
somigliano e riusare per tutte la stessa struttura, invece di memorizzarle una
per una. Allinea le lingue per avarizia: tenerle separate richiederebbe più
memoria di quanta ne abbia. Un indizio a favore viene da modelli piccoli
costruiti apposta: se a uno di questi si dà molta più memoria lasciandogli gli
stessi pochi testi, allinea le lingue di meno.

Un indizio di altro genere viene dallo smontare il modello pezzo per pezzo, e
riguarda la sua forma più che la sua grandezza. Il modello è una torre di piani
uguali, e a ogni piano lavorano in parallelo diversi lettori con
l'evidenziatore, le *teste* di attenzione. La torre si può ridurre togliendo
lettori oppure togliendo piani, e i due tagli non hanno lo stesso effetto. Se a
ogni piano si lascia un lettore solo, il trasferimento fra lingue regge ancora;
se si tolgono piani, peggiora, e peggiora tanto più quanti più piani si
tolgono. A costruire la rappresentazione comune alle lingue contribuisce più la
profondità della torre che la sua ampiezza.

Che la profondità conti, però, non vuol dire che più si sale meglio è. Supponi
di prendere una frase italiana, di fermarla a ogni piano e di cercare la sua
traduzione fra tante frasi inglesi: le risposte giuste sono più numerose ai
piani di mezzo. In cima alla torre, invece, ogni lingua torna riconoscibile come
tale, e le lingue si somigliano meno che a metà altezza.

Nessuna di queste prove, da sola, spiega perché mBERT funzioni, e la questione
resta aperta.

`````

`````{tab} Superiore

La spiegazione possibile del trasferimento si scrive in una riga di algebra. Per
un classificatore lineare $\operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ e
uno scarto medio $\boldsymbol{\delta}$ fra le rappresentazioni delle due
lingue, il punteggio di una frase traslata è
$(\mathbf{w}^\top\mathbf{x} + b) + \mathbf{w}^\top\boldsymbol{\delta}$, per
cui la decisione non cambia se $\mathbf{w}^\top\boldsymbol{\delta} \approx 0$,
cioè se lo scarto è quasi ortogonale al vettore dei pesi, e quindi quasi
parallelo all'iperpiano di decisione. Nessuno ha dimostrato che questa
condizione sia sempre soddisfatta.

Le prove raccolte sulle cause dell'allineamento sono di tre tipi, e portano in
direzioni diverse.

**Sovrapposizione di vocabolario.** Wu e Dredze {cite}`wu2019beto` valutano
mBERT su cinque compiti e trentanove lingue, e riscontrano che la
sovrapposizione delle sotto-parole è correlata positivamente con il
trasferimento zero-shot. La correlazione è forte in quattro compiti molto
diversi fra loro (riconoscimento di entità, POS tagging, parsing di dipendenze,
classificazione di documenti), mentre sul quinto, l'inferenza, non emerge. Si
tratta però di una correlazione, e due lavori la ridimensionano da direzioni
diverse. Pires e colleghi {cite}`pires2019multilingual` rappresentano in un
grafico, per ogni coppia fra sedici lingue, la resa sul riconoscimento di
entità in funzione della sovrapposizione, e trovano una curva piatta: la resa
resta fra il 40% e il 70% di F1 perfino per le coppie quasi prive di token in
comune, mentre un BERT solo inglese, usato come termine di paragone, precipita
fino a sfiorare lo zero. Karthikeyan e colleghi {cite}`karthikeyan2020cross`
costruiscono lingue sintetiche con sovrapposizione nulla e osservano un calo
minimo.

Il trasferimento sopravvive dunque senza token condivisi, e non richiede
nemmeno un alfabeto condiviso. Un mBERT rifinito soltanto sull'urdu, scritto in
grafia araba, etichetta le parti del discorso dell'hindi, scritto in
devanagari, con 91 punti di accuratezza, benché non abbia mai visto una parola
annotata in devanagari e la sovrapposizione di vocabolario sia di fatto nulla.
Nel verso opposto, dall'hindi all'urdu, si scende a 86: la simmetria non è
garantita.

Un'altra prova procede in senso inverso: invece di togliere ciò che le lingue
condividono, parte da un modello monolingue. Artetxe, Ruder e Yogatama
{cite}`artetxe2020cross` ne congelano tutto il corpo e riapprendono soltanto la
tabella di embedding per la lingua nuova, con lo stesso compito di
mascheramento, e il trasferimento avviene ugualmente. Basta quindi riapprendere
l'embedding in ingresso: a portare il trasferimento è il corpo del modello,
rimasto invariato.

**Architettura.** Karthikeyan e colleghi {cite}`karthikeyan2020cross` studiano
BERT bilingui addestrati sul russo e su un inglese artificiale (l'inglese con i
caratteri spostati, perché non condivida niente con l'altra lingua); il
compito è l'inferenza di XNLI, e il numero di parametri è fissato. Il numero di
teste conta poco: con una testa sola il divario fra le due lingue è di 14,2
punti, con dodici è di 13,3. La profondità conta di più: con sei strati il
divario sale a 15,2 punti, con uno solo a 21,6, mentre con ventiquattro scende a
11,3. Il numero totale di parametri conta meno della profondità, tranne quando
scende sotto una soglia minima.

**Capacità.** Dufter e Schütze {cite}`dufter2020identifying` addestrano BERT
piccoli su una lingua e su una sua copia artificiale, e trovano che la
multilingualità (*multilinguality*) dipende da pochi elementi, fra cui la
scarsità di parametri. Un modello grande quanto BERT-base, addestrato su quei
pochi dati, ha un indice di multilingualità più basso (0,58 contro 0,70), e la
perde del tutto se in più ciascuna lingua riceve una codifica posizionale
propria invece di condividerla. L'interpretazione è che il modello, quando
i parametri non bastano a tenere separate le lingue, sia costretto a
condividere strutture. Gli autori aggiungono che mBERT, con centoquattro
Wikipedia da imparare, potrebbe trovarsi già in quella condizione, ma non lo
misurano. Se così fosse, l'allineamento deriverebbe dalla scarsità di parametri
più che dal metodo, e la scarsità ha un rovescio molto concreto: la maledizione
della multilingualità.

Su un dato, invece, concordano tutti: l'allineamento non è uniforme lungo la
pila degli strati. Se per una frase in una lingua si cerca la traduzione fra
molte candidate in un'altra, dopo averla traslata dello scarto medio
$\boldsymbol{\delta}$, gli strati che funzionano meglio sono quelli intermedi:
nei dodici strati di mBERT il massimo cade fra il sesto e l'ottavo, e non in
cima, come si osserva nella Figura 3 di Pires e colleghi
{cite}`pires2019multilingual`. Gli strati alti tornano a specializzarsi sulla
lingua, mentre a metà altezza emerge la configurazione più vicina a una
interlingua. Questo andamento suggerisce che le rappresentazioni siano insieme
indipendenti dalla lingua (*language-agnostic*) e specifiche della lingua
(*language-specific*), a profondità diverse.

`````

## Allinearlo di proposito

L'allineamento, oltre che emergere da solo, si può anche chiedere
esplicitamente. Le strade seguite sono due, e si distinguono per l'unità che
allineano: la prima lavora sulle singole parole, la seconda sulle frasi intere.

`````{tab} Elementare

La prima strada è l'esercizio a buchi fatto su due frasi appaiate. Si mettono
una dopo l'altra una frase italiana e la sua traduzione inglese, e si coprono
alcune parole in tutte e due. Per indovinare una parola coperta nella frase
italiana, al modello conviene allora sbirciare nella frase inglese, e viceversa.
[Nessuno dice al modello che le due frasi significano la stessa cosa: gli si
rende conveniente scoprirlo da solo]{.pt-matita}.

Le frasi appaiate, però, bisogna averle. Fra l'italiano e l'inglese ce ne sono
milioni, e lo stesso vale per qualche decina di altre coppie di lingue; per
tutte le altre non ce n'è quasi nessuna, e si tratta proprio delle lingue che
avrebbero più bisogno d'aiuto. Di qui la scelta opposta, che funziona lo
stesso: nessuna frase appaiata, ma molto più testo di ogni genere, non soltanto
le Wikipedia ma tutto quello che si trova sul web. Se il modello ha abbastanza
testo da leggere, le lingue si avvicinano senza aiuto, e il vantaggio di
mostrargli le frasi appaiate si riduce.

La seconda strada lavora su frasi intere, e la sua forma tornerà
nell’{doc}`allineamento fra immagini e testo
</VisioneLinguaggio/allineare-due-spazi>`, con immagini e didascalie al posto
di frasi e traduzioni. Ogni frase viene letta da sola, senza mai vedere l'altra
lingua, e ridotta a un punto sulla mappa; poi si confrontano i punti, non le
frasi. Da una parte si mette un mucchietto di frasi italiane, dall'altra il
mucchietto mescolato delle loro traduzioni, e al modello si chiede di
appaiarle.

Il confronto si scrive in una griglia, con le frasi italiane sulle righe e
quelle inglesi sulle colonne: in ogni casella si annota quanto sono vicini i
due punti. Il modello viene allenato a far comparire i numeri grandi sulla
diagonale, dove ogni frase incontra la sua traduzione, e i numeri piccoli in
tutte le altre caselle.

Conviene che il mucchietto sia grande, e la griglia mostra perché. Con dieci
frasi per parte le caselle sono cento: dieci contengono gli appaiamenti giusti,
novanta quelli sbagliati, che il modello deve imparare a respingere. Con cento
frasi per parte le caselle diventano diecimila, e gli appaiamenti sbagliati
novemilanovecento. Gli esempi di ciò che non va appaiato crescono molto
più in fretta delle traduzioni che si sono dovute procurare, e non richiedono
alcun lavoro in più: li fornisce la griglia stessa.

Rispetto alla griglia di immagini e didascalie cambia, semmai, la severità, cioè
il margine con cui la casella giusta deve vincere. Nel caso delle traduzioni non
basta che la casella giusta abbia il numero più alto della sua riga: deve
superare tutte le altre con un certo scarto.

`````

`````{tab} Superiore

**XLM** {cite}`lample2019cross` introduce il *translation language modeling*
(TLM): data una coppia di frasi parallele $(x, y)$, le due frasi si concatenano
e si mascherano alcuni token in entrambe,

$$
\mathcal{L}_{\text{TLM}} = -\sum_{i \in \mathcal{M}_x} \log P\big(x_i \mid x_{\setminus \mathcal{M}_x},\, y_{\setminus \mathcal{M}_y}\big)
\;-\; \sum_{j \in \mathcal{M}_y} \log P\big(y_j \mid x_{\setminus \mathcal{M}_x},\, y_{\setminus \mathcal{M}_y}\big),
$$

in modo che, quando il contesto monolingue non basta, l'attenzione possa
attingere all'altra lingua. In altri termini, [TLM è mMLM con in più un
incentivo all'attenzione cross-lingua]{.pt-matita}, e su corpora paralleli
migliora sensibilmente l'allineamento. Il limite è altrettanto evidente, perché
TLM richiede testi paralleli, che abbondano per poche decine di coppie di lingue
e mancano quasi del tutto per le altre. **XLM-R**
{cite}`conneau2020unsupervised` fa la scelta opposta: usa soltanto mMLM, ma su
CommonCrawl invece che su Wikipedia, con una quantità di testo superiore di
ordini di grandezza, per un centinaio di lingue. Mostra così che, con un volume
di dati sufficiente, il segnale parallelo esplicito diventa meno necessario.

La via a **doppio encoder** (*dual encoder*), seguita da LaBSE
{cite}`feng2022language` e da modelli affini, cambia granularità: non predice
token, ma allinea *frasi*. Dato un batch di $N$ coppie parallele, una loss
contrastiva su una matrice di somiglianze $N \times N$ ne massimizza la
diagonale e ne minimizza il resto. È la stessa forma della loss illustrata nella
{numref}`fig-clip-matrice` per CLIP {cite}`radford2021learning`, nel capitolo
su visione e linguaggio, con la coppia (immagine, didascalia) al posto di
(frase, traduzione). Ne condivide anche il meccanismo decisivo: i negativi
ottenuti senza costo aggiuntivo, che crescono come $N^2$ e rendono prezioso un
batch grande.

LaBSE risale al luglio 2020 e CLIP al febbraio 2021, quindi LaBSE non eredita
niente da CLIP, e i due modelli non hanno nemmeno lo stesso antenato
dichiarato. LaBSE parte dal doppio encoder di Guo e colleghi
{cite}`guo2018effective`, addestrato a mettere in graduatoria le traduzioni, e
dalla softmax a margine additivo; l'articolo di CLIP indica invece come fonti
la *multi-class N-pair loss* di Sohn, la InfoNCE di van den Oord e colleghi
{cite}`oord2018representation` e ConVIRT. Li accomuna la forma: una softmax
sulle somiglianze di un batch, con i negativi presi dal batch stesso. Divergono
in un dettaglio: CLIP scala le somiglianze con una temperatura appresa,
mentre LaBSE sottrae un margine fisso alla diagonale, cioè chiede alla coppia
corretta non soltanto di prevalere sulle altre, ma di superarle di un certo
scarto. Temperatura e margine sono due modi diversi di regolare la severità
della loss.

Il risultato è un embedding di frase confrontabile fra lingue diverse, che
serve a recuperare traduzioni, a ripulire corpora paralleli raccolti dal web e a
cercare in un archivio scrivendo la domanda in un'altra lingua.

`````

## Rifinire in inglese, usare in italiano

Tutto questo serve a una procedura sola, che è la ragione pratica per cui i
modelli multilingui esistono: il **trasferimento zero-shot fra lingue**
(*zero-shot cross-lingual transfer*), dove *zero-shot* vuol dire «a zero
esempi». Si pre-addestra un modello su molte lingue; lo si rifinisce
(*fine-tuning*) su un compito con dati etichettati in una lingua sola,
tipicamente l'inglese, perché in inglese si concentra la maggior parte dei
dataset; infine lo si usa nelle altre lingue, senza un solo esempio etichettato
in quelle lingue. Per una lingua come l'italiano, ricca di testi ma meno
dell'inglese, la procedura fa spesso la differenza fra avere un programma che
funziona e non averlo.

Come termine di paragone si usano due metodi che passano per la traduzione
automatica: si possono tradurre nella lingua d'arrivo i dati etichettati in
inglese e rifinire il modello su quelli (*translate-train*), oppure tradurre in
inglese il testo da giudicare e usare il modello inglese (*translate-test*).
Questi due confronti accompagnano i risultati multilingui fin da XNLI
{cite}`conneau2018xnli`.

La prima avvertenza è che [la rifinitura consuma l'allineamento, perché i
parametri che si spostano per imparare il compito sono gli stessi che tenevano
vicine le lingue]{.pt-matita}. Liu e colleghi {cite}`liu2020continual` lo
misurano rifinendo un modello multilingue sul *POS tagging* inglese, cioè sul
compito di etichettare ogni parola di una frase come nome, verbo o aggettivo.
Prima della rifinitura il modello ritrovava la traduzione inglese di una frase
italiana 45 volte su cento; dopo, 26. La perplessità sul compito di
mascheramento in inglese, l'indice di quanto il modello resta indeciso
sulla parola coperta, peggiora di venti volte. Il fenomeno è la **dimenticanza
catastrofica** (*catastrophic forgetting*): la rete impara qualcosa di nuovo e
nel farlo cancella qualcosa di vecchio. Sulle reti neurali è descritto fin dal
1989 {cite}`mccloskey1989catastrophic`.

I rimedi mostrano che cosa si è perso. Se accanto al compito nuovo si rimette
il vecchio compito di mascheramento, la perplessità torna dov'era, ma le
traduzioni si ritrovano 25 volte su cento, ancora meno che con la sola
rifinitura: l'allineamento non era un semplice prodotto secondario del
mascheramento. Se si impedisce agli errori sul vecchio compito di crescere, una
parte dell'allineamento si salva, e le traduzioni si ritrovano 32 volte su
cento. Per superare il punto di
partenza bisogna chiedere, durante la rifinitura, proprio la proprietà che si
vuole conservare, cioè l'appaiamento delle frasi con le loro traduzioni: con un
vincolo che protegge insieme il mascheramento e l'appaiamento si arriva a 64
volte su cento, e con l'addestramento congiunto sui due compiti a 74. Tornano
così a servire le frasi appaiate, di cui quasi tutte le lingue sono prive.

La seconda avvertenza è che il trasferimento non è uniforme, e la sua
asimmetria riserva una sorpresa. Le lingue si possono raggruppare secondo
l'ordine in cui dispongono le parole nella frase. L'italiano, l'inglese e il
francese sono lingue **SVO**, soggetto-verbo-oggetto («il gatto morde il
cane»); il turco, il coreano e il giapponese sono lingue **SOV**,
soggetto-oggetto-verbo, e direbbero «il gatto il cane morde». Pires e colleghi
{cite}`pires2019multilingual` hanno misurato il trasferimento in tutte e quattro
le combinazioni possibili, sempre sul POS tagging. Il punteggio è la
percentuale di parole etichettate correttamente, mediata su tutte le coppie di
lingue diverse di ciascun gruppo. Rifinendo su una lingua SVO e valutando su
un'altra lingua SVO si ottiene 81,6; rifinendo su una SVO e valutando su una
SOV si scende a 66,5.

Fin qui i numeri sembrano confermare la morale consueta, «lingue simili, salto
facile», che è anche quella tratta dagli autori. Le altre due combinazioni,
però, ne mostrano la debolezza: rifinendo su una lingua SOV e valutando su
un'altra SOV si ottiene 64,2, mentre rifinendo su una SOV e valutando su una SVO
si ottiene 64,0. Lo scarto è di due decimi, contro i quindici punti che
separano le due combinazioni precedenti. Ne segue che condividere l'ordine delle
parole aiuta molto quando si parte da una lingua SVO e quasi per niente quando
si parte da una SOV: conta soprattutto la lingua da cui si parte. L'italiano
ricade nel caso più favorevole: chi misura la resa sull'italiano e ne deduce
quella «sulle altre lingue» sta misurando il caso più facile.

I due gruppi, però, non differiscono soltanto per l'ordine delle parole. Il
gruppo SVO raccoglie ventisei varietà, fra cui le due varianti del norvegese,
le due del portoghese e famiglie intere di lingue imparentate; il gruppo SOV ne
raccoglie dieci, in gran parte non imparentate fra loro e scritte in sette
alfabeti diversi (ma hindi e urdu sono la stessa lingua in due grafie). La
parentela, l'alfabeto condiviso e la quantità di testo disponibile agiscono
tutti nella stessa direzione dell'ordine delle parole, per cui quei quattro
numeri non permettono di isolare l'effetto dell'ordine.

## La maledizione della multilingualità

La capacità di un modello, cioè il numero dei suoi parametri, è finita, e le
lingue che il modello deve imparare se la dividono.

`````{tab} Elementare

Se un modello di dimensione fissa deve ospitare più lingue, a ciascuna resta
meno spazio. Per una lingua con pochi testi condividere il modello conviene,
perché guadagna dalla somiglianza con le lingue vicine più di quanto perda in
spazio. Se però si continuano ad aggiungere lingue, si arriva a un punto in cui
lo spazio manca a tutte, e da lì in poi ogni lingua in più peggiora un po’
tutte le altre, compresa quella che si voleva aiutare.

Per lo spazio, inoltre, non competono soltanto le lingue. Allungare l'elenco dei
mattoncini dà pezzi più sensati alle lingue piccole, ma ogni mattoncino in più
occupa un posto nello stesso modello e lo toglie a tutto il resto. Allo stesso
modo, girare la manopola delle dosi verso le lingue rare le aiuta, ma sottrae
turni alle lingue comuni. Non esiste una regolazione giusta in assoluto,
ma soltanto quella giusta rispetto alle lingue che interessano.

[Nessuno ha commesso un errore: la coperta è corta]{.pt-matita}. L'unico modo di
aggiungere lingue senza danneggiare le altre è ingrandire il modello. La strada
più diretta è dare a ogni lingua, a ogni piano, un pezzetto di macchina tutto
suo, che si accende soltanto sui suoi testi, e lasciare in comune il resto: così
il modello cresce insieme alle lingue, ma ogni frase ne attraversa sempre la
stessa quantità. Una strada più antica rinuncia invece ad aggiungere lingue:
addestra un modello dedicato a una famiglia di lingue vicine, che ha molto meno
da spartire. Il ragionamento è lo stesso che spiegava perché l'allineamento
emerge, ma rovesciato: condividere conviene finché la scarsità costringe a
farlo, e diventa un impaccio quando bisogna distinguere.

`````

`````{tab} Superiore

La **maledizione della multilingualità** (*curse of multilinguality*), misurata
da Conneau e colleghi {cite}`conneau2020unsupervised`, descrive che cosa succede
quando le lingue si dividono la capacità di un modello. A capacità fissa, la
prestazione media cross-lingua cresce con il numero di lingue fino a un massimo
e poi cala, perché diminuisce lo spazio di parametri disponibile per ciascuna
lingua. Aumentando i parametri del modello, la curva si sposta verso l'alto e
verso destra: [si tratta di un vincolo di capacità, non di metodo]{.pt-matita}.

Ne discendono due compromessi concreti nella progettazione di un modello
multilingue. Il primo riguarda il vocabolario condiviso: allargarlo offre
sotto-parole migliori alle lingue piccole, ma consuma parametri nella tabella di
embedding, che è già una frazione notevole del modello. Il secondo riguarda
l’$\alpha$ del ricampionamento: abbassarlo aiuta le lingue rare e sottrae dati
a quelle comuni. Non esiste dunque un valore giusto in assoluto, ma soltanto un
valore giusto rispetto alle lingue che interessano.

Le soluzioni proposte rinunciano a condividere tutti i parametri fra tutte le
lingue. La più diretta assegna a ogni lingua dei moduli propri (piccoli
strati inseriti in ogni blocco e attivi soltanto sulla loro lingua) e lascia
condiviso il resto. In questo modo la capacità totale cresce con le lingue,
mentre quella attiva per singolo token resta costante, e aggiungere una lingua
non sottrae risorse alle altre {cite}`pfeiffer2022lifting`. È la stessa
separazione fra parametri totali e parametri attivi che torna nei
{doc}`modelli a esperti <mixture-of-experts>`. Una soluzione più tradizionale
sono i modelli dedicati a famiglie linguistiche ristrette, che dividono la
capacità fra meno lingue.

`````

## Che cosa vuol dire, per l'italiano

L'italiano si trova in una posizione comoda, anche se non privilegiata. È
presente in tutti i modelli multilingui, ha abbastanza testo perché il
vocabolario condiviso gli riservi token adeguati, e ha in comune con l'inglese
l'ordine delle parole (soggetto, verbo, oggetto) e l'alfabeto, le
condizioni in cui il trasferimento zero-shot si è rivelato più efficace. Di
conseguenza un classificatore rifinito su dati inglesi funziona in italiano
meglio di quanto ci si aspetterebbe, e permette di costruire sistemi
funzionanti anche senza dataset italiani di dimensioni comparabili.

Questa comodità, però, nasconde due insidie. La prima è che [*funziona meglio
del previsto* non equivale a *funziona come in inglese*]{.pt-matita}. Il
divario esiste, e tende a essere più grande dove conta la **morfologia**, cioè
il modo in cui una parola cambia forma. In inglese, ad esempio, il verbo «to
walk» ha quattro forme: «walk», «walks», «walked», «walking». In italiano
«camminare» ne ha una cinquantina, e il modello deve imparare che appartengono
tutte allo stesso verbo, con molti meno esempi per ciascuna.

La seconda insidia è che le lingue minoritarie non godono di nessuno di questi
vantaggi. Il sardo, il friulano, il ladino e il napoletano scritto non hanno
abbastanza testo online per ottenere token dedicati nel vocabolario condiviso,
e la maledizione della multilingualità fa il resto. La copertura linguistica
dei modelli riflette in buona misura quali lingue hanno un'abbondante presenza
scritta online, e non quali lingue si parlano.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un modello multilingue non ha niente di speciale nell'architettura: lo
  stesso esercizio a buchi, cento Wikipedia nel pentolone invece di una, e una
  sola scatola di mattoncini (i pezzi di parola) per tutte le lingue. Poiché
  l'inglese sommergerebbe le altre lingue, le dosi si alterano in modo
  controllato: alle lingue piccole si danno più turni di quanti ne
  spetterebbero, e le proporzioni si appiattiscono verso la parità.
- L’allineamento fra lingue emerge da solo: nessuno mostra mai al modello una
  frase accanto alla sua traduzione, eppure le due finiscono vicine. Perché
  succeda non si sa fino in fondo. I pezzi di parola in comune aiutano, ma non
  sono indispensabili (toglierli di proposito cambia poco); contano più i piani
  della torre che i lettori in parallelo; e c'è chi sostiene che il modello
  allinei le lingue per avarizia, perché tenere separate cento lingue
  richiederebbe più memoria di quanta ne abbia.
- L’allineamento si può anche chiedere apertamente, in due modi: coprire
  alcune parole sia in una frase sia nella sua traduzione, messe una dopo
  l'altra, così che per indovinarle convenga sbirciare nell'altra lingua;
  oppure ridurre ogni frase, letta senza la sua traduzione, a un punto sulla
  mappa, e chiedere di appaiare un mucchietto di frasi con il mucchietto
  mescolato delle loro traduzioni, come si farà con immagini e didascalie nel
  {doc}`capitolo su visione e linguaggio </VisioneLinguaggio/overview>`.
- Lo scopo pratico di tutto questo è rifinire il modello in inglese e usarlo in
  italiano, senza un solo esempio etichettato in italiano. Le avvertenze sono
  due. La rifinitura consuma l'allineamento, perché i numeri interni che si
  spostano per imparare il compito sono gli stessi che tenevano vicine le
  lingue. E il salto da una lingua all'altra non riesce allo stesso modo in
  tutte le direzioni: conta la lingua da cui si parte più della somiglianza fra
  le due.
- La maledizione della multilingualità: lo spazio di un modello è una coperta
  corta. Oltre un certo numero di lingue, ogni lingua in più peggiora un po’
  tutte le altre, e l'unico rimedio completo è un modello più grande.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un modello multilingue si ottiene senza cambiare nulla dell'architettura: lo
  stesso compito di mascheramento, testi di molte lingue e un vocabolario di
  sotto-parole condiviso. Lo squilibrio fra le lingue si corregge campionando
  con $q_i \propto p_i^{\alpha}$, che appiattisce le proporzioni.
- L’allineamento fra lingue emerge da solo, senza che nessun termine della
  loss lo chieda. Le sue cause non sono del tutto chiare: la sovrapposizione di
  vocabolario è correlata con il trasferimento ma non è necessaria, la
  profondità conta più del numero di teste, e c'è chi sostiene che il modello
  allinei le lingue perché la capacità limitata lo costringe a condividere
  strutture.
- L’allineamento si può chiedere esplicitamente. TLM maschera coppie di frasi
  parallele; la via a doppio encoder allinea frasi intere con una loss
  contrastiva della stessa forma di quella che userà CLIP, con (frase,
  traduzione) al posto di (immagine, didascalia).
- Il trasferimento zero-shot fra lingue (rifinire in inglese, usare in
  italiano) è la ragione pratica di tutto questo. Il fine-tuning, però, erode
  l'allineamento, e il trasferimento non è simmetrico: conta più la lingua di
  partenza (nel campione, quelle SVO) della somiglianza fra le due.
- La maledizione della multilingualità: a capacità fissa, oltre un certo
  numero di lingue la resa media cala. È un vincolo di capacità, che si allenta
  con un modello più grande o con moduli propri per ogni lingua.
```
`````
