---
titolo_ricerca: "Modelli n-gram: scommettere sulla parola dopo"
descrizione: "Come un modello di linguaggio prevede la parola successiva
  contando le coppie: bigrammi, il problema degli zeri, la perplessità e il
  codice in Python."
---
# Scommettere sulla prossima parola: i modelli n-gram

San Pietroburgo, inverno 1913. Andrej Andreevič Markov, cinquantaseienne,
matematico dell'Accademia Imperiale delle Scienze, ha davanti a sé l’*Evgenij
Onegin* di Puškin, il romanzo in versi che ogni russo conosce a memoria, e una
matita. Ricopia le prime 20.000 lettere, tutto il primo capitolo e parte del
secondo, eliminando spazi e punteggiatura. Le dispone in duecento tabelle
da dieci righe per dieci colonne, e poi conta a mano le vocali e le consonanti
{cite}`markov1913essai`. Il primo risultato non sorprende: il 43 per cento
delle lettere sono vocali. Il secondo è più interessante. Dopo una consonante
viene una vocale circa due volte su tre (0,663), mentre dopo un'altra vocale ne
viene una appena una volta su otto (0,128). Le lettere di Puškin non
sono indipendenti l'una dall'altra come i numeri estratti al lotto: ogni
lettera *ricorda* quella che la precede.

Il motivo di quel lavoro era una polemica matematica. La legge dei grandi
numeri afferma un fatto che tutti conosciamo per esperienza: se lanci una
moneta dieci volte, le teste possono essere sette, ma se la lanci diecimila
volte la frazione di teste si avvicina molto alla metà. Il collega moscovita
Pavel Nekrasov sosteneva che questa legge valesse solo per eventi indipendenti,
cioè per prove che non conservano memoria l'una dell'altra, come appunto i
lanci di una moneta. Per smentirlo Markov, polemista di rara costanza, costruì
la teoria delle sequenze in cui ogni evento dipende dal precedente; oggi le
chiamiamo catene di Markov, e sono quelle della {doc}`sezione di matematica
</Matematica/catene-di-markov>`. Poi andò a cercare quella dipendenza dentro un
capolavoro della letteratura, e presentò i conteggi all'Accademia il 23
gennaio 1913.

Le stesse catene si ritrovano in altri campi dell'intelligenza artificiale. Nei
{doc}`processi decisionali di Markov </ReinforcementLearning/mdp-valore>` del
Reinforcement Learning, l'ambiente in cui si muove un agente è una catena di
Markov arricchita da azioni e ricompense. Nei {doc}`modelli di diffusione
</ModelliDiffusione/overview>` una catena aggiunge rumore a un'immagine un poco
alla volta, perché il modello impari a invertire il processo e a ripulirla. In
tutti questi casi la struttura è la stessa: il passo successivo dipende
solo dallo stato in cui ci si trova.

Trentacinque anni dopo, nell'articolo del 1948 sulla {doc}`teoria
dell'informazione </Matematica/teoria-informazione>`
{cite}`shannon1948mathematical`, Claude Shannon usa gli stessi conteggi con lo
scopo opposto: non per *capire* un testo, ma per *generarne* uno.

Il suo metodo è artigianale quanto quello di Markov, e chiunque può ripeterlo
con un libro qualsiasi. Scrivi su un foglio una lettera a caso, ad esempio la
*g*. Apri il libro in un punto qualunque, scorri il testo fino alla prima *g* e
guarda quale lettera la segue: se è una *a*, scrivi *a* sul foglio. Poi
richiudi il libro, riaprilo da un'altra parte, cerca la prima *a* e copia la
lettera che viene subito dopo. Continuando così, il foglio si allunga di una
lettera alla volta. Ogni lettera nuova viene da un testo vero, ma da un punto
del libro che non ha alcun legame con quello da cui veniva la lettera
precedente. Shannon chiamò queste sequenze «approssimazioni in serie».

Lo stesso metodo si applica alle parole: si cerca nel libro l'ultima parola
scritta, invece dell'ultima lettera, e si copia la parola che la segue. Si
ottengono così sequenze come *«THE HEAD AND IN FRONTAL ATTACK ON AN ENGLISH
WRITER THAT THE CHARACTER OF THIS POINT…»*. Ogni gruppo di due o tre parole
suona naturale, mentre l'insieme non significa nulla.

Tre anni dopo, con un esperimento di predizione, Shannon stimò quanto l'inglese
fosse prevedibile lettera per lettera {cite}`shannon1951prediction`. Il
risultato è circa un bit per lettera, il valore che fissa il limite della
{doc}`compressione </Matematica/teoria-informazione>`. Un bit corrisponde a una
domanda con risposta sì o no: chi conosce bene l'inglese indovina in
media la lettera successiva con una sola domanda, purché ben scelta. Le lettere
sono ventisei, eppure una domanda basta quasi sempre, perché le lettere
precedenti hanno già ristretto la scelta a una o due candidate (dopo una «q»,
ad esempio, viene quasi sempre una «u»). Nei rari casi in cui la scelta resta
ampia servono più domande, e la media tiene conto anche di quelli.

Il matematico che contava le lettere a Pietroburgo e l'ingegnere dei laboratori
Bell condividono l'idea da cui partono i modelli di linguaggio: [il linguaggio
si può modellare come una catena di scommesse, in cui ogni elemento si prevede
a partire da quelli che lo precedono]{.pt-matita}.

Nella classificazione basata sul sacchetto di parole, «Il gatto nero salta sul
muro» e «Il muro nero salta sul gatto» avevano la stessa rappresentazione,
perché l'ordine delle parole andava perduto. Qui l'ordine torna al centro.
Costruiamo il modello più semplice che scommette sulla parola successiva, il
modello **n-gram**, che per decenni è stato lo strumento principale dell'NLP
statistico. Il nome indica la lunghezza del gruppo di parole che il modello
considera: se le parole sono due il gruppo si chiama **bigramma**, se sono tre
**trigramma**, e in generale $n$ sta per un numero qualsiasi.

## La lingua come catena di scommesse

Un **modello di linguaggio** (*language model*) è un sistema che assegna una
probabilità a una frase o, in modo equivalente, che scommette sulla parola che
verrà dopo: a ogni parola possibile assegna la probabilità di essere la
successiva, date quelle già lette. Sembra un esercizio astratto, eppure lo si
incontra di continuo: è la barra dei suggerimenti sulla tastiera del telefono,
il correttore che preferisce «buona serata» a «buona serrata», il componente
che permette a un riconoscitore vocale di scegliere la trascrizione che
«suona» più italiana.

`````{tab} Elementare

Prova a completare questa frase: «Il gatto nero salta sul…». Una risposta ti è
venuta subito: «muro», forse «tetto», di sicuro non «marmellata». Come fai a
saperlo? Hai letto e ascoltato milioni di frasi, e *sai che cosa viene di
solito dopo che cosa*.

Un modello n-gram fa la stessa cosa con un quaderno. Leggi una quantità enorme
di testo con la matita in mano: ogni volta che incontri la parola «gatto», vai
alla pagina intestata a «gatto» e annoti la parola che la segue. Alla fine
della lettura quella pagina ti dice già come scommettere. Se dopo «gatto» hai
trovato 3 parole in tutto, 2 volte «nero» e 1 volta «bianco», scommetti su
«nero» con fiducia 2 su 3 e su «bianco» con fiducia 1 su 3.

Tutto questo si regge su un patto. A rigore, per scommettere bene dovresti
tener conto di *tutta* la frase letta fino a quel punto. Ma [quasi nessuna
frase intera compare due volte, nemmeno in una biblioteca, quindi non avresti
mai dei conteggi su cui basarti]{.pt-matita}. Il patto, lo stesso che Markov
aveva fatto con le sue vocali, consiste nel fingere che conti solo l'ultima
parola (le coppie, il bigramma) o le ultime due (le terne, il trigramma). È una
semplificazione dichiarata, e funziona molto meglio di quanto ci si
aspetterebbe.

`````

`````{tab} Superiore

Un modello di linguaggio stima la probabilità congiunta di una sequenza di
parole $w_1, \dots, w_N$. La regola della catena la scompone, senza
alcuna approssimazione, in un prodotto di probabilità condizionate:

$$
P(w_1, \dots, w_N) = \prod_{t=1}^{N} P(w_t \mid w_1, \dots, w_{t-1}),
$$

dove $w_t$ è la parola in posizione $t$ e ogni fattore è la probabilità della
parola successiva dato il prefisso. [La difficoltà sta nella stima di questi
fattori: i prefissi lunghi sono quasi tutti unici, e i loro conteggi valgono
zero o uno]{.pt-matita}. L’**ipotesi di Markov** (*Markov assumption*) tronca
la storia alle ultime $n-1$ parole:

$$
P(w_t \mid w_1, \dots, w_{t-1}) \;\approx\; P(w_t \mid w_{t-n+1}, \dots, w_{t-1}).
$$

Con $n=2$ si ottiene il bigramma, $P(w_t \mid w_{t-1})$, e con $n=3$ il
trigramma. Le probabilità condizionate si stimano per massima verosimiglianza
(MLE), il metodo già incontrato in {doc}`Probabilità e statistica
</Matematica/probabilita-statistica>`, e le stime sono semplici frequenze
relative:

$$
P(w_t \mid w_{t-1}) = \frac{C(w_{t-1}\, w_t)}{C(w_{t-1})},
$$

dove $C(\cdot)$ conta le occorrenze nel corpus di addestramento: la stima è il
numero di volte in cui compare la coppia $w_{t-1} w_t$, diviso il numero di
volte in cui compare $w_{t-1}$. Queste frazioni massimizzano la verosimiglianza
del corpus. Fissato il contesto $h = w_{t-1}$, la parte della
log-verosimiglianza che dipende dalle $p(w \mid h)$ è
$\sum_w C(h\,w) \log p(w \mid h)$, da massimizzare con il vincolo
$\sum_w p(w \mid h) = 1$. Introducendo un moltiplicatore di Lagrange $\mu$ si
ottiene $C(h\,w)/p(w \mid h) = \mu$ per ogni $w$, cioè $p(w \mid h) \propto
C(h\,w)$, e il vincolo fissa $\mu = \sum_w C(h\,w) = C(h)$.

Nella pratica si adottano due accorgimenti. Il primo è delimitare ogni frase
con i simboli di inizio e di fine, `<s>` e `</s>`, così che anche la prima
parola e la fine della frase diventino fattori ordinari del prodotto. Il
secondo è calcolare i prodotti di molte probabilità piccole come somme di
logaritmi, per evitare l’*underflow*, come già in Naive Bayes.

`````

## Tre frasi e un quaderno di conteggi

Per vedere il modello all'opera basta un corpus giocattolo di tre frasi:

1. «il gatto nero salta sul muro»
2. «il gatto bianco dorme sul divano»
3. «il cane guarda il gatto nero»

Vogliamo contare le coppie di parole adiacenti. Prima, però, aggiungiamo a ogni
frase due segnali, uno di inizio e uno di fine, che si scrivono `<s>` e `</s>`.
Il segnale di inizio fornisce una «parola precedente» anche alla prima parola
della frase, che altrimenti non ne avrebbe e su cui non si potrebbe
scommettere. Il segnale di fine trasforma la conclusione della frase in una
scommessa come le altre. Arrivato a «muro», infatti, il modello deve poter
decidere se la frase finisce lì o continua, e senza un simbolo che significhi
«la frase finisce» non avrebbe modo di esprimerlo.

I calcoli che seguono usano la notazione della *probabilità condizionata*:
$P(\text{gatto} \mid \text{il})$ si legge «la probabilità di *gatto*, sapendo
che la parola precedente è *il*». La barra verticale significa «dato che», e
separa ciò su cui si scommette, a sinistra, da ciò che si sa già, a destra.

Per un bigramma la probabilità condizionata è una frazione: il numero di volte
in cui una parola ne ha seguita un'altra, diviso il numero di volte in cui
quest'altra è comparsa. I conteggi che servono si possono raccogliere in un
quaderno con una pagina per ogni parola, e sulla pagina di «il» si annotano le
parole che lo hanno seguito, ciascuna con il numero di volte. Sul nostro corpus
si ottiene:

- ogni frase comincia con «il»: $P(\text{il} \mid \langle s \rangle) = 3/3 = 1$;
- «il» compare 4 volte, seguito 3 volte da «gatto» e 1 da «cane»:
  $P(\text{gatto} \mid \text{il}) = 3/4 = 0{,}75$ e
  $P(\text{cane} \mid \text{il}) = 0{,}25$;
- «gatto» compare 3 volte, seguito 2 volte da «nero» e 1 da «bianco»:
  $P(\text{nero} \mid \text{gatto}) = 2/3$;
- «nero» compare 2 volte: una seguita da «salta», una a fine frase:
  $P(\text{salta} \mid \text{nero}) = 0{,}5$;
- «sul» compare 2 volte, seguito una volta da «muro» e una da «divano»:
  $P(\text{muro} \mid \text{sul}) = 0{,}5$.

[La probabilità della frase intera è il prodotto delle scommesse lungo la
catena]{.pt-matita}. Si moltiplica, e non si somma, per la stessa ragione per
cui la probabilità di ottenere due sei di fila con un dado è un sesto di un
sesto. Perché esca la frase intera devono riuscire tutte le scommesse, una dopo
l'altra, e ciascuna si gioca su ciò che è già uscito.

$$
\begin{aligned}
P(\text{il gatto nero salta sul muro})
&= 1 \cdot 0{,}75 \cdot \tfrac{2}{3} \cdot 0{,}5 \cdot 1 \cdot 0{,}5 \cdot 1 \\
&= 0{,}125,
\end{aligned}
$$

dove i sette fattori sono, nell'ordine: «il» a inizio frase, «gatto» dopo
«il», «nero» dopo «gatto», «salta» dopo «nero», «sul» dopo «salta» (unica
continuazione vista: probabilità 1), «muro» dopo «sul», e la chiusura di frase
dopo «muro».

Un ottavo, preso da solo, sembra poco. Per giudicarlo bisogna chiedersi quante
frasi diverse potrebbe produrre questo modello. Sono infinite, perché la catena
si biforca e torna su sé stessa. Si biforca dove una parola ha più
continuazioni possibili: dopo «il», ad esempio, può venire «gatto» o «cane».
Torna su sé stessa dopo «guarda», che è seguito di nuovo da «il»: il ciclo
«il cane guarda il» si può quindi ripetere tutte le volte che si vuole.

Su infinite frasi possibili, un ottavo della probabilità totale concentrato su
una frase sola è moltissimo: se il modello si mettesse a inventare frasi, una
volta su otto produrrebbe esattamente questa. Il motivo non è che il modello la
conosca a memoria: la probabilità di una frase dipende soltanto dalle
biforcazioni che attraversa. A ogni biforcazione il modello guarda la sola
parola precedente, e tratta questa frase come tutte le altre. Per questo «il
gatto bianco dorme sul muro», che nel corpus non c'è, riceve lo stesso ottavo,
e «il gatto nero», che si ferma prima, riceve addirittura un quarto.

## Gli zeri, o la maledizione delle coppie mai viste

Proviamo ora con «il cane nero salta sul divano». La frase è un italiano
ineccepibile, eppure il modello le assegna probabilità zero: la coppia «cane
nero» non compare mai nel corpus, quindi $P(\text{nero} \mid \text{cane}) = 0$,
e un solo fattore nullo annulla l'intero prodotto. [Il modello confonde «mai
visto» con «impossibile»]{.pt-matita}.

Non si tratta di un difetto del nostro corpus giocattolo: succede sempre, e un
calcolo veloce lo mostra. Jurafsky e Martin {cite}`jurafsky2026speech`
considerano l'opera omnia di Shakespeare, che contiene circa 884.000 parole in
tutto ma solo 29.000 parole diverse, perché le stesse parole ritornano di
continuo. Le coppie possibili sono allora 29.000 per 29.000, cioè poco più di
800 milioni. Le coppie che Shakespeare ha scritto davvero, contate nelle
edizioni precedenti dello stesso manuale, sono circa 300.000: il 99,96 per
cento delle coppie possibili non compare nemmeno una volta in tutto
Shakespeare.

E l'opera di Shakespeare non è un corpus giocattolo. Qualunque testo
nuovo conterrà coppie legittime che il modello non ha mai visto: quasi tutte le
coppie possibili mancano dal quaderno, e questa è la condizione normale del
linguaggio, non un'eccezione. Il fenomeno prende il nome di **sparsità**
(*sparsity*). I rimedi si chiamano **smoothing** (in italiano *lisciamento*) e
consistono nel togliere un po’ di probabilità alle coppie osservate per
assegnarla a quelle mai osservate.

`````{tab} Elementare

Ogni pagina del quaderno ha dodici righe, una per ciascuna delle undici parole
del corpus più una per il segnale di fine frase. Sulla pagina intestata a
«cane» una riga sola è scritta: dopo «cane» è venuto «guarda», una volta. Le
altre undici righe sono bianche, e una riga bianca vale zero.

Il rimedio più semplice è la «regola del +1» di Laplace, già incontrata nel
filtro antispam: si passa sul quaderno e si segna un trattino su ogni riga,
anche su quelle bianche. Per «cane nero», sopra la linea di frazione, al posto
dello zero va il trattino appena aggiunto: 1. Sotto la linea vanno le volte in
cui è comparso «cane», una sola, più i 12 trattini appena distribuiti, cioè
$1 + 12 = 13$. La probabilità
di «nero» dopo «cane» passa così da 0 a $1/13$, circa 0,08: è piccola, ma non
è più zero.

I trattini aggiunti tolgono probabilità alle righe che erano già piene.
La pagina di «il» dava a «gatto» probabilità $3/4 = 0{,}75$. Adesso sopra la
linea c'è $3 + 1$, e sotto ci sono le 4 comparse di «il» più i 12 trattini,
cioè $(3+1)/(4+12) = 4/16 = 0{,}25$. La fiducia di ogni pagina è una torta
sola, che ora si divide fra dodici righe, dieci delle quali sono rimaste sempre
bianche. Con un vocabolario vero, di decine di migliaia di righe per pagina, il
+1 porta quasi tutta la torta alle righe delle coppie mai viste. Un
trattino più sottile, mezzo o un decimo, ne sposta di meno, ma la parte
spostata finisce sempre in parti uguali su tutte le righe bianche.

Un altro rimedio usa un secondo quaderno, tenuto accanto a quello delle
coppie. È meno informativo ma ha poche righe bianche: registra soltanto quanto
è comune ogni parola, senza guardare quale parola la precedeva. Quando la riga
della coppia è bianca si chiude il primo quaderno e si apre il secondo, dove la
domanda è più facile: quanto è comune «nero»? Anche la probabilità data in
questo modo va tolta a qualche altra riga, perché la torta deve restare
intera. Invece di aggiungere un trattino a ogni riga, allora, si trattiene un
poco da ogni coppia vista, e quel mucchietto è tutto ciò che si divide fra le
righe mancanti.

Si può fare ancora meglio senza aspettare la riga bianca: si tengono aperti
tutti e due i quaderni a ogni parola, e si fa la media dei loro giudizi. Il
primo è preciso quando la riga c'è e non dice nulla quando manca; il secondo
risponde sempre, ma in modo generico. Nella media si dà più peso al primo
quando ha qualcosa da dire, e con le terne di parole i quaderni da tenere
aperti diventano tre. I pesi non si scelgono a occhio. Si mettono da parte
alcune frasi, senza annotarle nel quaderno, e si tengono i pesi che ne
prevedono meglio il seguito.

`````

`````{tab} Superiore

Lo smoothing add-1 di Laplace, identico a quello visto per Naive Bayes,
aggiunge 1 a ogni conteggio:

$$
P_{+1}(w_t \mid w_{t-1}) = \frac{C(w_{t-1}\, w_t) + 1}{C(w_{t-1}) + |V|},
$$

dove $|V|$ è la cardinalità del vocabolario. Compare al denominatore perché il
+1 va attribuito a tutte le $|V|$ continuazioni possibili, e le probabilità
devono continuare a sommare a uno. Sul corpus giocattolo $|V| = 12$: le undici
parole distinte più `</s>`, che è una continuazione come le altre, mentre `<s>`
non vi rientra, perché non viene mai predetto. La coppia mai vista riceve
$P_{+1}(\text{nero} \mid \text{cane}) = (0+1)/(1+12) \approx 0{,}077$, ma la
coppia frequente scende a $P_{+1}(\text{gatto} \mid \text{il}) = (3+1)/(4+12) =
0{,}25$, contro lo $0{,}75$ della stima MLE.

Add-1 sposta *troppa* massa di probabilità verso gli eventi non osservati. La
variante add-$k$ aggiunge $k \ll 1$ invece di $1$, con $k|V|$ al denominatore,
e sposta meno massa. La quota spostata resta però distribuita in parti uguali
su tutte le continuazioni mai viste, e per un modello di linguaggio neppure
questa variante funziona bene. Le alternative più solide sono due, spesso
combinate:

- **interpolazione**: si combinano sempre le stime dei diversi ordini,

  $$
  \hat{P}(w_t \mid w_{t-1}) = \lambda_1\, P(w_t) + \lambda_2\, P(w_t \mid w_{t-1}),
  \qquad \lambda_1 + \lambda_2 = 1,
  $$

  dove i pesi $\lambda_i$ non si fissano a mano ma si ottimizzano su un insieme
  di validazione; con i trigrammi si aggiunge un terzo termine. È
  l'interpolazione lineare di Jelinek e Mercer {cite}`jelinek1980interpolated`.
  In una versione più raffinata i pesi dipendono dal contesto,
  $\lambda_i(w_{t-1})$, e danno più peso al bigramma nei contesti in cui il
  bigramma è stato osservato spesso;

- **backoff**: si usa l'ordine più alto quando il suo conteggio è positivo, e
  altrimenti si *ripiega* sull'ordine inferiore. La forma classica è il
  backoff di Katz {cite}`katz1987estimation`, che combina due fattori con
  funzioni distinte. Il primo è lo **sconto di Good e Turing**. Sia $N_r$ il
  numero di bigrammi distinti osservati esattamente $r$ volte: un conteggio $r$
  si ricalcola come $r^* = (r+1)\,N_{r+1}/N_r$, e la massa lasciata agli eventi
  mai visti è $N_1/N$, dove $N = \sum_r r\,N_r$ è il numero totale di
  occorrenze di bigrammi. Questa massa coincide con la frazione delle occorrenze
  che cadono su bigrammi visti una volta sola. Katz applica lo sconto ai soli
  conteggi piccoli ($r \le 5$), per i quali la stima di Good e Turing è
  affidabile.

  Il secondo è un peso di ripiego $\alpha(w_{t-1})$. Dopo lo sconto, la somma
  delle probabilità dei bigrammi osservati dopo $w_{t-1}$ è inferiore a 1, e
  il resto varia da un contesto all'altro. Il peso ridistribuisce questo resto
  sulle continuazioni mai osservate dopo $w_{t-1}$, in proporzione a $P(w_t)$,
  e riporta così la probabilità totale a 1.

  Diverso dallo sconto di Good e Turing è lo **sconto assoluto**
  (*absolute discounting*), su cui si basa il metodo di Kneser–Ney: a ogni
  conteggio si sottrae la stessa quantità, qualunque sia il suo valore.

Queste famiglie di metodi sono state confrontate in modo sistematico nello
studio empirico di Chen e Goodman {cite}`chen1999empirical`, che per anni è
stato il riferimento di chi costruiva modelli n-gram.

`````

Ripiegare sulla frequenza della singola parola nasconde però una trappola,
illustrata da un esempio diventato classico. In un corpus americano la parola
*Francisco* è frequente, perché si parla spesso di San Francisco, ma compare
quasi solo dopo *San*. Se il bigramma non è mai stato osservato e si
ripiega sulla sola frequenza, si finisce per scommettere su *Francisco* in
posti dove non può stare, e per completare *«I can't see without my reading
___»* con *Francisco* invece che con *glasses*. In italiano succede lo stesso:
«soppiatto» non è una parola rara, ma compare quasi soltanto nell'espressione
fissa «di soppiatto». La frequenza di una parola, in altri termini, non dice
quanto la parola sia *versatile*, cioè in quanti contesti diversi può
comparire.

`````{tab} Elementare

Prendi due conoscenti e conta le foto in cui compaiono. Il primo è in mille
foto, ma sempre della stessa festa: è inseparabile dal padrone di casa, e
altrove non l'hai mai visto. Il secondo è in cento foto, ma di cento feste
diverse. Chi è più probabile incontrare a una festa *nuova*? Il secondo,
naturalmente: il primo compare spesso, ma non va da nessuna parte senza il suo
amico.

Su questa idea si basa il rimedio proposto nel 1995 da Reinhard Kneser e
Hermann Ney, che si riassume in una riga: quando devi ripiegare sulla parola
singola, non chiederti «quante volte l'ho vista?», ma «dopo quante parole
diverse l'ho vista?». «Francisco» e «soppiatto» hanno conteggi alti, ma
compaiono quasi sempre dopo la stessa parola, e per questo sono cattivi
candidati per riempire una riga bianca nuova. Una parola vista dopo cento
parole diverse, invece, è una buona scommessa quasi ovunque.

Ora il mucchietto messo da parte ha una misura e una destinazione. A ogni coppia
vista si toglie sempre la stessa quantità, che qui fissiamo a tre quarti di
unità: una coppia vista dieci volte scende a 9,25, una vista una volta sola
scende a 0,25. La coppia che aveva molti conteggi quasi non se ne accorge,
quella che ne aveva uno solo ne perde tre quarti; ed è giusto così, perché una
coppia vista una volta sola poteva essere un caso. Il mucchietto si divide poi
in proporzione alle feste frequentate da ogni parola, cioè al numero di parole
diverse dopo cui è comparsa. Così chi era frequente, ma sempre nello stesso
posto, non ne riceve quasi niente. La torta resta intera, e cambia soltanto il
modo di dividerla.

`````

`````{tab} Superiore

Lo smoothing di **Kneser–Ney** {cite}`kneser1995improved` sostituisce, nel
termine di ripiego, la frequenza dell'unigramma con la **probabilità di
continuazione** (*continuation probability*):

$$
P_{\text{cont}}(w) =
\frac{\bigl|\{\, w' : C(w'\, w) > 0 \,\}\bigr|}
     {\bigl|\{\, (u, v) : C(u\, v) > 0 \,\}\bigr|},
$$

dove il numeratore conta i *contesti distinti* in cui $w$ è comparsa, cioè
quante parole diverse l'hanno preceduta almeno una volta, e il denominatore,
che normalizza, è il numero di bigrammi distinti del corpus. Per «Francisco»,
ad esempio, il numeratore vale 1, o poco più, per quanto alta sia la sua
frequenza.

L'articolo originale del 1995, *Improved Backing-off for M-gram Language
Modeling*, introduce $P_{\text{cont}}$ in un modello di ripiego e la ricava,
in prima approssimazione, imponendo che il modello con smoothing conservi le
distribuzioni marginali degli unigrammi osservate nel corpus.

La forma interpolata, quella che si usa oggi, si deve a Chen e Goodman
{cite}`chen1999empirical`. Gli autori dimostrano che lo sconto assoluto,
l'interpolazione e la conservazione delle marginali conducono a questa
formulazione, e i loro esperimenti mostrano che supera sistematicamente quella
di ripiego.
Goodman mostra poi che, sotto ipotesi dichiarate, uno smoothing ottimo deve
conservare le marginali {cite}`goodman2001bitextended`. Per il bigramma la
forma interpolata è

$$
P_{KN}(w_t \mid w_{t-1}) =
\frac{\max\bigl(C(w_{t-1}\, w_t) - d,\; 0\bigr)}{C(w_{t-1})}
+ \lambda(w_{t-1})\, P_{\text{cont}}(w_t),
$$

dove $d$ è uno sconto assoluto sottratto a ogni conteggio positivo e

$$
\lambda(w_{t-1}) = \frac{d}{C(w_{t-1})}\,\bigl|\{\, w : C(w_{t-1}\, w) > 0 \,\}\bigr|
$$

è la massa sottratta dallo sconto (uno sconto $d$ per ogni continuazione
distinta osservata dopo $w_{t-1}$), che viene ridistribuita secondo
$P_{\text{cont}}$ affinché la somma delle probabilità sia 1. Il valore di $d$
si stima dai dati come $d = N_1/(N_1 + 2N_2)$, dove $N_r$ è il numero di
bigrammi osservati esattamente $r$ volte; quando la stima manca si usa
$0{,}75$. Per ordini più alti la formula si applica ricorsivamente: il
trigramma scontato ripiega sul bigramma, e a ogni livello inferiore i
conteggi grezzi sono sostituiti dai conteggi di continuazione. Solo il
livello più alto usa i conteggi effettivi.

La variante «modificata» di Chen e Goodman usa tre sconti diversi, a seconda
che il conteggio valga 1, 2 o di più, e nel loro studio supera in modo
sistematico tutti gli altri algoritmi provati. Da allora è il termine di
confronto per ogni modello n-gram, ed è l'unico metodo di stima implementato
da KenLM, la libreria più usata.

`````

## La pagella del modello: la perplessità

Un modello di linguaggio si valuta con la perplessità (*perplexity*), definita
in {doc}`Teoria dell'informazione </Matematica/teoria-informazione>` come
l'esponenziale dell'entropia per parola. Il suo valore si legge come un
*fattore di ramificazione* (*branching factor*) medio, cioè come il numero di
facce del dado che il modello lancia a ogni scommessa. Con
perplessità 2, ad esempio, il modello esita fra due parole soltanto; con
perplessità 100 ne ha davanti cento, tutte ugualmente plausibili. Quanto più
la perplessità è bassa, tanto meglio il modello scommette.

`````{tab} Elementare

Il calcolo si fa in tre passi, e sulla nostra frase si può seguire tutto a
mano.

Il primo passo è moltiplicare le scommesse appena calcolate:
$1 \times 0{,}75 \times \frac{2}{3} \times 0{,}5 \times 1 \times 0{,}5 \times
1 = 0{,}125$, un ottavo. I fattori sono sette, uno per ogni scommessa: sei per
le parole della frase e uno per la chiusura, che è anch'essa una scommessa,
perché il modello deve decidere che la frase finisce lì.

Il segnale di inizio, invece, non entra fra le scommesse. La scommessa sulla
prima parola c'è, ed è il primo dei sette fattori; ma il segnale che la
precede non va indovinato, perché c'è sempre. Contarlo sarebbe come mettere in
pagella un esame che passano tutti: il voto migliorerebbe senza che nessuno
abbia studiato di più.

Il secondo passo è capovolgere: uno diviso un ottavo fa 8. Il prodotto era
tanto più vicino a uno quanto più la frase era probabile; capovolto, il numero
va nel verso opposto, e diventa tanto più grande quanto più il modello ha
«esitato» sull'intera frase. Per una frase di cui il modello era certo
varrebbe uno, il valore più basso possibile.

Questo numero, però, dipende dalla lunghezza della frase: su una frase lunga
il doppio lo stesso modello scommette il doppio delle volte ed esita di più, e
così due frasi di lunghezza diversa non si possono confrontare.

Il terzo passo riporta il risultato alla singola scommessa. Le scommesse erano
sette, e il risultato totale è un prodotto di sette fattori: cerchiamo allora
il numero che, moltiplicato per sé stesso fino ad avere sette fattori, dà 8. È
la radice settima di 8, che funziona come la radice quadrata con sette fattori
invece di due, e vale circa 1,35. Infatti $1{,}35$ elevato a $7$ fa poco più di
$8$, come puoi verificare con la calcolatrice del telefono. Questa è la
perplessità: un dado da 1,35 facce, cioè quasi nessun dubbio.

`````

`````{tab} Superiore

Su una sequenza di $N$ token la perplessità è

$$
\mathrm{PP} = P(w_1, \dots, w_N)^{-1/N},
$$

cioè l'inverso della probabilità del testo, riportato al singolo token dalla
media geometrica. È la stessa quantità $2^H$ della teoria dell'informazione,
dove $H$ è la cross-entropia media per token misurata in bit, cioè con il
logaritmo in base due, la stessa base del `math.log2` con cui il programma del
bigramma esegue il calcolo.

Si noti che, a rigore, «cross-entropia» è il nome di un limite, il *tasso* di
cross-entropia. Su un testo finito si misura la log-verosimiglianza media per
token cambiata di segno, che tende a quel limite soltanto se il processo che
genera il testo è stazionario ed ergodico e se il testo è abbastanza lungo.
Per una frase di sette token il nome è usato in senso lato.

La base del logaritmo non cambia il valore della perplessità:
$\mathrm{PP} = 2^{H_2} = e^{H_e}$, con $H_2$ in bit e $H_e$ in nat.
Nell'addestramento di una rete si incontra la seconda forma:
`nn.CrossEntropyLoss` di PyTorch restituisce la log-verosimiglianza negativa
media in nat, e la perplessità ne è l'esponenziale.

Con un tokenizzatore a sotto-parole, però, la perplessità per token dipende
dal tokenizzatore, e due modelli con vocabolari diversi non si possono
confrontare in questo modo. Si confrontano invece in **bit per carattere**
(*bits per character*),
$\mathrm{BPC} = \frac{N_{\text{token}}}{N_{\text{caratteri}}}
\log_2 \mathrm{PP}_{\text{token}}$, che divide i bit totali necessari a
codificare il testo per il numero dei suoi caratteri, una grandezza
indipendente dalla segmentazione.

Quando le frasi sono delimitate da `<s>` e `</s>`, nel conteggio di $N$ entra
anche `</s>`, che è un token predetto come gli altri. `<s>` invece no, perché
non viene mai predetto: è il contesto da cui parte la prima predizione. Per
«il gatto nero salta sul muro» $N$ vale sette e non sei, secondo la
convenzione di Jurafsky e Martin {cite}`jurafsky2026speech`.

Includere anche `<s>` falserebbe la misura, e nel verso che meno ci si
aspetta. Se le frasi si concatenano, dopo `</s>` viene `<s>` con probabilità
quasi 1: si aggiungerebbe quindi un fattore che lascia il prodotto invariato e
un token che porta $N$ a otto. La radice diventa di grado più alto e la
perplessità diminuisce, cioè migliora senza che le predizioni siano cambiate.
Sulla frase di prima si passerebbe da $8^{1/7} \approx 1{,}35$ a
$8^{1/8} \approx 1{,}30$.

`````

```{figure} ../figures/perplexity-sorpresa-modello.svg
:name: fig-perplessita-frase
:alt: "La frase «Il gatto dorme sul divano» scritta parola per parola in cinque riquadri, più un sesto riquadro per la chiusura di frase, e sotto ciascuno una barretta con la probabilità che il modello gli aveva assegnato: 0,60 su «Il», 0,15 su «gatto», 0,30 su «dorme», 0,45 su «sul», 0,12 su «divano», che è la parola meno prevista ed è evidenziata, e 0,50 sulla chiusura. In fondo, in un riquadro, il prodotto delle sei probabilità, circa 0,00073, e la perplessità che ne risulta, circa 3,3 alternative effettive per token."
:width: 96%

La perplessità si costruisce parola per parola: si moltiplicano le scommesse
e, con la radice, si riporta il prodotto a una scommessa sola. La chiusura di
frase è una scommessa come le altre, e per questo ha il suo riquadro. Nessuna
parola, da sola, decide il punteggio.
```

La perplessità ha un limite, che nasce dal fatto di essere una media. La
{numref}`fig-perplessita-frase` lo mostra su un'altra frase, «Il gatto dorme
sul divano», con le probabilità di un modello qualunque. Nella media ogni
scommessa conta una volta, cioè un sesto ciascuna. Ciò che ciascuna porta nella
media, però, è la sua *sorpresa*, il logaritmo dell'inverso della probabilità,
che è tanto più grande quanto più la parola era improbabile. Ecco, scommessa
per scommessa, la quota della sorpresa totale, e i due numeri della figura:

```python
import math

# le scommesse di un modello qualunque sulla frase della figura
scommesse = {"il": 0.60, "gatto": 0.15, "dorme": 0.30, "sul": 0.45,
             "divano": 0.12, "</s>": 0.50}
# la sorpresa di una scommessa: più la parola era improbabile, più è grande
sorpresa = {w: -math.log(p) for w, p in scommesse.items()}
totale = sum(sorpresa.values())
for w, s in sorpresa.items():
    quota = s / totale
    print(f"{w:7} p = {scommesse[w]:.2f}   quota della sorpresa {quota:4.0%}")
print(f"prodotto {math.prod(scommesse.values()):.5f}, "
      f"perplessità {math.exp(totale / len(scommesse)):.1f}")
```

```text
il      p = 0.60   quota della sorpresa   7%
gatto   p = 0.15   quota della sorpresa  26%
dorme   p = 0.30   quota della sorpresa  17%
sul     p = 0.45   quota della sorpresa  11%
divano  p = 0.12   quota della sorpresa  29%
</s>    p = 0.50   quota della sorpresa  10%
prodotto 0.00073, perplessità 3.3
```

La scommessa su «il», a cui il modello dava 0,60, porta il sette per cento
della sorpresa totale; quella su «divano», data a 0,12, porta il ventinove.
Ma in un testo vero le parole ovvie sono la grande maggioranza, e quelle su
cui si misura davvero la qualità di un modello sono poche. Nella media le
seconde spariscono fra le prime, e un modello può ottenere un ottimo punteggio
complessivo pur scommettendo male proprio dove contava.

Torniamo alla frase «il gatto nero salta sul muro». Il bigramma a conteggi
grezzi, senza alcun aggiustamento, le assegnava probabilità $0{,}125$ in 7
scommesse, sei per le parole e una per la chiusura di frase. Indicando la
perplessità con $\mathrm{PP}$, il calcolo si scrive in una sola riga:

$$
\mathrm{PP} = 0{,}125^{-1/7} = 8^{1/7} \approx 1{,}35.
$$

L'esponente contiene due operazioni in un solo passaggio: il segno meno
capovolge il valore ($0{,}125$ diventa 8), e la frazione $1/7$ corrisponde
alla radice settima.

Un dado da 1,35 facce vuol dire quasi nessun dubbio. Il risultato è troppo
buono per essere credibile, e infatti stiamo barando: abbiamo valutato il
modello *sulla frase con cui l'abbiamo addestrato*, che è la prima del corpus.
[La perplessità va sempre misurata su un testo di test, mai visto in
addestramento]{.pt-matita}. Su un testo nuovo, senza smoothing, basta un
bigramma mai visto per mandarla all'infinito.

Rifacciamo allora la misura in modo corretto, usando lo smoothing di Laplace
e tre frasi che il modello non ha mai letto. La prima,
«il gatto nero salta sul divano», è nuova ma composta solo di coppie già viste:
è la frase senza sorprese. La seconda, «il cane nero salta sul divano»,
differisce dalla prima per una sola parola, che crea una coppia mai vista. La
terza, «divano sul salta nero gatto il», è la prima scritta al contrario: è la
frase rovesciata. Il programma del bigramma dà perplessità 5,5 alla frase senza
sorprese, 7,0 a quella con la coppia mai vista e 14,2 a quella rovesciata.

Quel 5,5 si potrebbe leggere come l'effetto di aver smesso di barare, ma
sarebbe una lettura sbagliata. Sulla frase senza sorprese, infatti, il
bigramma a conteggi grezzi dà di nuovo 1,35, esattamente come sulla frase di
addestramento, perché su un corpus di tre frasi «muro» e «divano» compaiono
negli stessi posti, sempre dopo «sul» e sempre a fine frase.

Ne segue che il salto da 1,35 a 5,5 è dovuto interamente allo smoothing, che
toglie probabilità alle coppie viste per assegnarla a quelle mai viste; e su
un vocabolario di dodici parole la quota spostata è enorme. La misura onesta,
comunque, è il 5,5.

L’1,35 di prima era ottimista per due ragioni: era misurato sulla frase di
addestramento, e con i conteggi grezzi, senza lo smoothing di Laplace. Su
questo corpus conta soltanto la seconda; su un corpus vero la prima pesa
quanto la seconda, e spesso di più.

Restano i due confronti fra le tre frasi, e ciascuno mostra una cosa diversa.
Passando dalla frase senza sorprese a quella con la coppia mai vista,
quell'unica coppia fa salire la perplessità di poco più di un quarto, da 5,5 a
7,0. Passando dalla frase senza sorprese a quella rovesciata, le stesse sei
parole in un ordine diverso la moltiplicano per due e mezzo abbondante,
da 5,5 a 14,2.

L'ordine delle parole, che il modello a sacchetto di parole scartava, qui
diventa decisivo: guardando solo le coppie di parole vicine, il modello
distingue una frase italiana da una sequenza disordinata.

Per avere un'idea dei valori su dati reali c'è l'esperimento classico riportato
da Jurafsky e Martin {cite}`jurafsky2026speech`: tre modelli addestrati su 38
milioni di parole del *Wall Street Journal* e valutati su un milione e mezzo di
parole tenute da parte. La perplessità scende da circa 960 con l’**unigramma**
a 170 con il bigramma e a circa 110 con il trigramma. L'unigramma è il modello
che scommette guardando solo quanto è comune una parola, senza considerare
nemmeno l'ultima parola letta: è il gradino sotto il bigramma.

I tre modelli usano lo stesso vocabolario, perché la perplessità si può
confrontare solo a parità di vocabolario. È un **vocabolario chiuso**, in cui
le parole escluse diventano `<UNK>`, e nelle edizioni precedenti del manuale
contava circa ventimila parole. I modelli neurali faranno molto meglio, e
saranno valutati con la stessa misura.

## La passeggiata del bigramma

Un modello che assegna probabilità può anche generare testo. Si parte dal
segnale di inizio frase e si apre la sua pagina del quaderno: dopo l'inizio è
sempre venuto «il». Si scrive «il» e si passa alla sua pagina,
dove si trova che «il» è seguito tre volte su quattro da «gatto» e una volta su
quattro da «cane».

A questo punto si estrae a caso la parola successiva, non con un dado equo ma
in proporzione ai conteggi: è come pescare a occhi chiusi da un sacchetto con
quattro foglietti, tre con scritto «gatto» e uno con scritto «cane». Dalla
parola estratta si riparte allo stesso modo, fino al segnale di fine. È il
procedimento di Shannon con il libro aperto a caso, reso automatico.

Sul nostro corpus di tre frasi questa passeggiata produce frasi come «il cane
guarda il cane guarda il gatto nero» ({numref}`fig-passeggiata`). Ogni passo è
corretto, perché tutte le coppie compaiono nel corpus, ma la frase gira in
tondo. Su corpora veri succede la stessa cosa, in forma meno evidente: come
nelle approssimazioni di Shannon, [il testo *suona giusto da vicino ed è
sconnesso da lontano*]{.pt-matita}.

```{figure} ../figures/passeggiata-bigramma.svg
:name: fig-passeggiata
:alt: "In alto una frase si scrive parola per parola, «il cane guarda il cane guarda il gatto nero», e due archetti sotto di essa collegano ciascun «guarda» al «il» che lo segue, cioè le due volte in cui la passeggiata torna sui propri passi. Sotto, un riquadro mostra a ogni passo la pagina del quaderno intestata all'ultima parola scritta, con le continuazioni viste nel corpus disegnate come barrette lunghe quanto i loro foglietti: dopo «il» ci sono «gatto» tre su quattro e «cane» uno su quattro, dopo «cane» soltanto «guarda», e alla fine, dopo «nero», la scommessa è pari fra «salta» e la fine della frase. La barretta della parola pescata è in terracotta, le altre smorzate."
:width: 100%

La passeggiata del bigramma, passo per passo. In alto cresce la frase; sotto,
a ogni passo, si apre la pagina del quaderno intestata all'ultima parola
scritta, con i foglietti che contiene e quello pescato. I due archetti segnano
le volte in cui da «guarda» si torna a «il», che sono i punti in cui il testo
gira in tondo: nessuna scommessa è sbagliata, eppure il ciclo si chiude.
```

`````{tab} Elementare

Il nostro modello ha una memoria da pesce rosso: quando sceglie la parola
nuova ricorda solo l'ultima che ha scritto, o le ultime due. È come
attraversare una città chiedendo indicazioni a un passante diverso a ogni
incrocio, senza mai dire da dove sei partito: ogni singolo consiglio è
ragionevole, ma il percorso nel suo insieme non porta da nessuna parte.

Allungare la memoria sembrerebbe facile: si passa dalle coppie alle terne,
dalle terne alle quaterne, e così via. Ma il quaderno diventa enorme. Per
ogni parola in più da ricordare, il numero delle pagine si moltiplica per il
numero di parole del vocabolario, e quasi tutte le pagine resterebbero bianche,
perché quelle combinazioni non compaiono nemmeno in una biblioteca intera.

C'è poi un difetto più sottile: per il quaderno «gatto» e «micio» sono due
parole senza alcun legame. Aver letto mille volte «il gatto dorme» non aiuta
minimamente a scommettere su «il micio dorme». Servirebbe un modello capace di
capire che parole *simili* meritano scommesse *simili*. Un modo di
rappresentare le parole che lo permette si è già incontrato: sono gli
embedding, che collocano «gatto» e «micio» vicini invece di trattarli come due
numeri qualunque. Il passo successivo sono le reti che scommettono sulla parola
dopo partendo da questa rappresentazione.

`````

`````{tab} Superiore

I limiti del modello n-gram sono strutturali, e non dipendono dalla taratura:

- Crescita esponenziale dello spazio dei contesti. Gli n-gram possibili sono
  $|V|^{\,n}$: i contesti sono $|V|^{\,n-1}$, ciascuno con $|V|$
  continuazioni. Con un vocabolario di 50.000 parole i bigrammi possibili sono
  $2{,}5 \times 10^9$ e i trigrammi $1{,}25 \times 10^{14}$. In memoria si
  conservano solo quelli osservati, che sono una frazione minima dei possibili.
  Per questo oltre $n = 4$ o $5$ il guadagno di un ordine in più si riduce, e a
  prevalere è la sparsità.
- Nessuna generalizzazione tra parole simili. Gli n-gram operano su simboli
  discreti: $C(\text{il gatto dorme})$ non trasferisce nulla a
  $P(\text{dorme} \mid \text{il micio})$, perché «gatto» e «micio» sono
  identificativi distinti, privi di qualunque struttura geometrica. Gli
  {doc}`embedding </NaturalLanguageProcessing/rappresentare-testo>` superano
  questo limite, perché collocano le parole in $\mathbb{R}^d$, dove la
  similarità si può misurare.

Il modello di linguaggio neurale proposto da Yoshua Bengio e colleghi nel 2003
{cite}`bengio2003neural`, con embedding e una rete feed-forward su una
finestra fissa, supera il limite della somiglianza ma non quello della
memoria. Le reti ricorrenti (RNN) superano anche il secondo, perché il loro
stato nascosto riassume in un vettore di dimensione fissa l'intero prefisso,
anziché le sole ultime $n-1$ parole.

La quantità da stimare resta la stessa, $P(w_t \mid w_{<t})$, appresa con la
stessa cross-entropia e valutata con la stessa perplessità: cambia solo
quanta parte del contesto il modello può usare. Portato all'estremo con i
Transformer, lo stesso schema darà origine a GPT {cite}`brown2020language`.

`````

## Un bigramma in quaranta righe di Python

Un bigramma si costruisce contando, e sul corpus di tre frasi bastano le
funzioni di base di Python, senza librerie esterne.

Il programma esegue quattro operazioni, nell'ordine. La prima costruisce il
quaderno: scorre le tre frasi coppia per coppia e conta quante volte ogni
parola ne segue un'altra. La seconda calcola le due frazioni, quella dei
conteggi grezzi e quella con lo smoothing di Laplace.

La terza genera la passeggiata: parte dal segnale di inizio e pesca dal
sacchetto dei foglietti finché non estrae il segnale di fine. La quarta
calcola la perplessità di una frase: moltiplica le scommesse, capovolge il
risultato e ne prende la radice, come nel calcolo fatto a mano sulla prima
frase del corpus. Al posto delle moltiplicazioni somma i logaritmi, che è lo
stesso calcolo scritto in modo che il computer non perda cifre significative.

```python
import math
import random
from collections import Counter, defaultdict

corpus = [
    "il gatto nero salta sul muro",
    "il gatto bianco dorme sul divano",
    "il cane guarda il gatto nero",
]

INIZIO, FINE = "<s>", "</s>"

# 1. Conteggi: conta[w1][w2] = quante volte w2 segue w1
conta = defaultdict(Counter)
for frase in corpus:
    parole = [INIZIO] + frase.split() + [FINE]
    for w1, w2 in zip(parole, parole[1:]):
        conta[w1][w2] += 1

vocabolario = {w for frase in corpus for w in frase.split()} | {FINE}
V = len(vocabolario)                      # 12: 11 parole + </s>

# 2. Probabilità: massima verosimiglianza e Laplace
def p_mle(w1, w2):
    tot = sum(conta[w1].values())
    return conta[w1][w2] / tot if tot else 0.0

def p_laplace(w1, w2):
    return (conta[w1][w2] + 1) / (sum(conta[w1].values()) + V)

print(p_mle("il", "gatto"))       # tre volte su quattro
print(p_mle("cane", "nero"))      # lo zero che azzera tutto
print(p_laplace("cane", "nero"))  # un tredicesimo: piccola ma viva

# 3. Generazione: una passeggiata di scommesse da <s> a </s>
def genera(seme):
    rng = random.Random(seme)
    parola, frase = INIZIO, []
    while len(frase) < 20:
        seguiti = conta[parola]
        parola = rng.choices(list(seguiti), weights=seguiti.values())[0]
        if parola == FINE:
            break
        frase.append(parola)
    return " ".join(frase)

for seme in range(3):
    print(genera(seme))

# 4. Perplessità di una frase secondo il modello lisciato
def perplessita(frase):
    parole = [INIZIO] + frase.split() + [FINE]
    log2p = sum(math.log2(p_laplace(w1, w2))
                for w1, w2 in zip(parole, parole[1:]))
    return 2 ** (-log2p / (len(parole) - 1))

# nessuna delle tre è nel corpus di addestramento: si valuta su testo nuovo
for frase in ["il gatto nero salta sul divano",     # senza sorprese
              "il cane nero salta sul divano",      # una coppia mai vista
              "divano sul salta nero gatto il"]:    # la rovesciata
    print(f"{perplessita(frase):5.1f}  {frase}")
```

```text
0.75
0.0
0.07692307692307693
il cane guarda il gatto nero
il cane guarda il gatto nero
il cane guarda il cane guarda il gatto nero
  5.5  il gatto nero salta sul divano
  7.0  il cane nero salta sul divano
 14.2  divano sul salta nero gatto il
```

La generazione con il seme 2 entra nel ciclo «il cane guarda il cane
guarda…»: a ogni passo il bigramma vede solo l'ultima parola, e dopo «guarda»
il ritorno a «il» è una continuazione legittima.

Le ultime tre righe sono le perplessità commentate a proposito della pagella
del modello, tutte misurate su frasi che il modello non ha mai letto. I
conteggi su cui il programma si basa sono dello stesso tipo di quelli che
Markov fece a matita nel 1913.

## Gli n-gram non sono morti

[Le reti neurali non hanno reso superflui gli n-gram, e la ragione è il
costo]{.pt-matita}. Una rete neurale si addestra ripassando molte volte sugli
stessi dati e correggendo ogni volta milioni di parametri con il gradiente, e
quando la rete è grande serve una scheda grafica, una GPU.

Per costruire un n-gram, invece, basta leggere il corpus una volta sola e
riempire il quaderno dei conteggi; per usarlo basta aprire il quaderno alla
pagina giusta.

Nel 2006, ad esempio, Google distribuì i conteggi dei gruppi di al massimo
cinque parole (i 5-grammi), estratti da circa mille miliardi di parole del web
{cite}`brants2006web`: modelli giganteschi costruiti, in fondo, con la matita
di Markov. A quella scala Brants e colleghi rinunciarono perfino a far sommare
a uno le probabilità, e usarono un ripiego semplificato che chiamarono *stupid
backoff* {cite}`brants2007large`.

Per lungo tempo la barra dei suggerimenti delle tastiere dei telefoni è stata
un n-gram con smoothing, abbastanza piccolo e veloce da funzionare direttamente
sul dispositivo; oggi è affiancato da reti compatte. Nel riconoscimento vocale,
come racconta il {doc}`capitolo sul riconoscimento del parlato
</SpeechRecognition/overview>`, il modello di linguaggio si combina con il
modello acustico per scegliere fra trascrizioni che all'orecchio suonano
uguali, come «l'ago» e «lago». Per anni quel modello di linguaggio è stato un
n-gram. Quando serve una probabilità *subito*, su un hardware qualunque,
contare resta un'ottima soluzione.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un modello di linguaggio scommette su quale parola viene dopo, e la
  probabilità di una frase intera è il prodotto di tutte le scommesse, una
  dopo l'altra. L'idea nasce con Markov, che nel 1913 conta a matita le
  lettere dell’*Onegin*, e con le «approssimazioni» di Shannon del 1948,
  costruite sfogliando libri a caso.
- Il patto degli n-gram consiste nel fingere che conti solo l'ultima parola
  letta (le coppie, il bigramma) o le ultime due (le terne, il trigramma),
  perché una frase intera non si ripete quasi mai e non la si potrebbe
  contare. Le scommesse stanno in un quaderno, con una pagina per ogni parola
  su cui sono annotate le parole che l'hanno seguita e quante volte.
- Una coppia mai vista vale zero, e uno zero azzera la probabilità dell'intera
  frase: il modello confonde «mai visto» con «impossibile». Il rimedio più
  semplice è la regola del $+1$, che aggiunge un conteggio a tutte le coppie,
  ma con un vocabolario vero porta quasi tutta la probabilità alle coppie
  mai viste. Si ottiene di più combinando il giudizio della coppia con quello
  della parola singola, o ripiegando sul secondo quando il primo manca; e
  ancora di più con Kneser–Ney, che non chiede quante volte una parola è
  comparsa, ma in quanti posti diversi («Francisco» è frequentissimo, ma non va
  da nessuna parte senza «San»).
- La perplessità è la pagella del modello: il numero di facce del dado con cui
  il modello esita a ogni scommessa, e più è bassa, meglio il modello
  scommette. Va misurata su un testo mai letto durante l'addestramento,
  altrimenti si bara; ed è una media, in cui le poche scommesse difficili si
  perdono fra le tante facili.
- Un n-gram sa anche generare testo, lanciando il suo dado truccato una parola
  alla volta: il risultato suona giusto da vicino e non porta da nessuna parte
  da lontano, perché il modello ha una memoria da pesce rosso. Allungare la
  memoria riempie il quaderno di pagine bianche, e comunque per il quaderno
  «gatto» e «micio» restano due parole senza legame: sono queste le due
  ragioni che portano alle reti ricorrenti.
- Gli n-gram sono ancora in uso: nelle tastiere che suggeriscono la parola,
  come supporto al riconoscimento vocale, e come termine di paragone
  velocissimo che funziona su qualunque computer, senza GPU.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Un modello di linguaggio assegna una probabilità a una frase scomponendola,
  con la regola della catena, in probabilità condizionate della parola
  successiva. L'idea nasce con i conteggi a mano di Markov sull’*Onegin*
  (1913) e con le «approssimazioni» di Shannon (1948).
- L’ipotesi di Markov tronca la storia alle ultime $n-1$ parole e dà i
  bigrammi e i trigrammi. La stima MLE è un rapporto di conteggi,
  $C(w_{t-1} w_t) / C(w_{t-1})$.
- I conteggi nulli confondono «mai visto» con «impossibile», e per questo
  serve lo smoothing. Il +1 di Laplace è semplice ma sposta troppa massa;
  l'interpolazione combina sempre gli ordini, il backoff passa dall'uno
  all'altro. Kneser–Ney sostituisce la frequenza con il numero di *contesti
  distinti* («Francisco» è frequente ma compare solo dopo «San»). Nasce come
  modello di ripiego e si usa nella forma interpolata di Chen e Goodman, che
  si ricava imponendo la conservazione delle marginali ed è rimasta la linea
  di base fino all'arrivo dei modelli neurali.
- La perplessità, il $2^H$ della teoria dell'informazione, è la misura con
  cui si valuta il modello. Va calcolata su un testo di test, mai su quello di
  addestramento, e si confronta solo a parità di vocabolario; fra
  tokenizzatori diversi si usano i bit per carattere.
- Un n-gram genera testo campionando una parola dopo l'altra, e il risultato
  è corretto da vicino e sconnesso da lontano. I limiti sono strutturali: i
  contesti possibili sono $|V|^{\,n-1}$, e manca qualunque generalizzazione
  tra parole simili; sono le ragioni che portano alle RNN.
- Gli n-gram sono ancora in uso: nelle tastiere predittive, nella fusione con
  il modello acustico del riconoscimento vocale, come linee di base
  velocissime senza GPU.
```
`````
