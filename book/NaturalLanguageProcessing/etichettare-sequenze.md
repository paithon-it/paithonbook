---
titolo_ricerca: "POS tagging e NER: un'etichetta per ogni parola"
descrizione: "Come si etichetta ogni parola di una frase: parti del discorso,
  entità nominate, HMM e Viterbi, una BiLSTM e il modo giusto di misurare i
  risultati."
---
# Un'etichetta per ogni parola: POS tagging e riconoscimento di entità

«La vecchia porta la sbarra». Leggi la frase una prima volta: c'è un'anziana
signora («la vecchia») che trasporta («porta») una sbarra di ferro. Ora
rileggila assegnando alle parole ruoli diversi: c'è una porta malandata, «la
vecchia porta», che sbarra il passaggio a una donna. In questa seconda lettura
«la» non è più un articolo ma il pronome che indica la donna, e «sbarra» è un
verbo. La punteggiatura non c'entra: le stesse cinque parole, nello stesso
ordine, formano due frasi italiane complete e sensate.

L'ambiguità è interamente grammaticale, e riguarda quattro parole su cinque:
«vecchia» può essere nome o aggettivo, «porta» nome o verbo, «la» articolo o
pronome, «sbarra» nome o verbo. Quando sceglie una delle due letture, chi legge
assegna a ogni parola il suo ruolo nella frase, senza accorgersene.

Noi compiamo questa scelta in una frazione di secondo. Una macchina, invece,
deve compierla *esplicitamente*, cioè scrivere accanto a ogni parola
un'etichetta che ne indica il ruolo. È il compito chiamato **part-of-speech
tagging** (POS, etichettatura delle parti del discorso), uno dei più antichi
dell'NLP.

Un compito affine è il **riconoscimento di entità nominate**, che tutti
indicano con la sigla inglese **NER**, da *named entity recognition*, e che
abbiamo già incontrato nella {doc}`panoramica del capitolo <overview>`. I due
compiti si trattano insieme perché hanno la stessa forma, un'etichetta per ogni
parola, e la stessa storia. Questa storia comincia prima delle reti neurali,
con i modelli probabilistici, dagli HMM della fine degli anni Ottanta ai CRF
del 2001, e prosegue con le reti ricorrenti dei {doc}`modelli di sequenza
<modelli-sequenza>`.

## Le parti del discorso

A scuola questo esercizio si chiamava analisi grammaticale: articolo, nome,
verbo, aggettivo… Il POS tagging è la stessa analisi, svolta da un algoritmo su
milioni di frasi. Il risultato si scrive unendo a ogni parola la sua etichetta
con una barra. Nella frase di esempio «su» e «il» compaiono separati, perché
l'analisi grammaticale scompone la preposizione articolata «sul»:

> Il/`DET` gatto/`NOUN` nero/`ADJ` salta/`VERB` su/`ADP` il/`DET` muro/`NOUN`

Le sigle vengono dall'inglese: `DET` è il *determiner*, cioè l'articolo; `NOUN`
è il nome, `ADJ` l'aggettivo, `VERB` il verbo; `ADP` è l’*adposition*, una
categoria unica, valida in ogni lingua, che comprende sia le nostre
preposizioni sia le posposizioni. Le posposizioni, presenti in alcune lingue,
hanno la stessa funzione delle preposizioni ma si collocano dopo il nome. Le
altre dodici etichette corrispondono alle categorie che si imparano a scuola,
con qualche distinzione in più: pronome, avverbio, nome proprio, ausiliare,
numerale, interiezione, i due tipi di congiunzione, le particelle, la
punteggiatura, i simboli, e un'etichetta di riserva per le parole che non
rientrano in nessuna di queste categorie.

Perché l'etichettatura funzioni in lingue diverse serve però un inventario di
categorie comune a tutte. Lo ha fornito il progetto **Universal Dependencies**
{cite}`nivre2016universal`, un lavoro collettivo in cui molti linguisti
annotano testi reali, parola per parola, con criteri uniformi e con la stessa
notazione.

Quando il progetto fu presentato, nel 2016, le lingue erano 33; oggi sono più
di centocinquanta. Il nome parla di «dipendenze», e non di categorie, perché la
parte principale di quel lavoro riguarda un livello superiore di analisi,
quello della {doc}`struttura della frase <struttura-frase>`. Le diciassette
etichette sono la base su cui quella struttura si costruisce.

`````{tab} Elementare

«Porta» è un oggetto in «la porta cigola» e un’azione in «Maria porta il
pane»: la stessa parola svolge due mestieri diversi. Le categorie grammaticali
sono appunto i *mestieri* delle parole: il nome indica cose e persone, il verbo
racconta azioni, l'articolo accompagna il nome. La difficoltà è che alcune
parole svolgono due mestieri, e passano dall'uno all'altro senza nessun
segnale. Una parola come «ancora» è una parte della nave se la pronunci *àncora*
e un avverbio se la pronunci *ancóra*. Scritte sulla pagina, le due «ancora»
sono identiche, e soltanto le parole intorno rivelano quale delle due hai
davanti. Etichettare le parti del discorso vuol dire proprio questo: [guardare
il contesto e decidere, parola per parola, quale mestiere sta
svolgendo]{.pt-matita}.

Nel vocabolario le parole con due mestieri sono poche: aprendolo a caso, quasi
ogni voce ne ha uno solo. Sono però parole che ricorrono di continuo («porta»,
«ancora», «la»), e in una frase qualsiasi ne incontri più d'una.

I linguisti del progetto Universal Dependencies hanno compilato una lista di 17
mestieri che vale per l'italiano come per il finlandese o il giapponese, una
specie di stele di Rosetta della grammatica. La lingua cambia di continuo,
mentre la lista resta ferma, e il motivo sta nel modo in cui i mestieri
accolgono le parole. Alcuni mestieri assumono parole nuove in continuazione:
«googlare» è un verbo nato da poco, e di nomi nuovi ne arrivano ogni
settimana. Altri hanno smesso di assumere da secoli, e nessuno si mette a
inventare un articolo. Le parole nuove, quando arrivano, trovano posto in un
mestiere che esiste già, e l'elenco dei mestieri non cambia.

`````

`````{tab} Superiore

Formalmente il POS tagging è un problema di **etichettatura di sequenze**: data
la frase $w_1, \dots, w_n$, si deve produrre la sequenza di etichette $t_1,
\dots, t_n$, una per token. La struttura del problema è più semplice di quella
della {doc}`traduzione <seq2seq-traduzione>`, perché non ci sono riordinamenti
e le due sequenze hanno la stessa lunghezza. La difficoltà si concentra
nell'ambiguità: [le parole ambigue sono una minoranza del vocabolario, ma sono
fra le più frequenti]{.pt-matita}. Con il tagset del Penn Treebank, che conta
45 etichette per l'inglese, le parole ambigue sono il 14–15% dei tipi di parola
ma il 55–67% delle occorrenze in un testo. Con un altro tagset, come le 17
etichette universali, le percentuali cambiano.

Il tagset di riferimento è quello universale di Universal Dependencies
{cite}`nivre2016universal`, composto da 17 categorie valide per tutte le lingue
del progetto:

| Classi aperte | Classi chiuse | Altro |
|---|---|---|
| `NOUN` nome | `DET` determinante | `PUNCT` punteggiatura |
| `PROPN` nome proprio | `PRON` pronome | `SYM` simbolo |
| `VERB` verbo | `ADP` adposizione | `X` altro |
| `ADJ` aggettivo | `AUX` ausiliare | |
| `ADV` avverbio | `CCONJ` cong. coordinante | |
| `INTJ` interiezione | `SCONJ` cong. subordinante | |
| | `NUM` numerale | |
| | `PART` particella | |

Le classi *aperte* accolgono di continuo parole nuove («googlare» è un `VERB`
recente), mentre quelle *chiuse* non ne accolgono quasi mai: nessuno conia
nuovi articoli. Sull'inglese giornalistico i tagger moderni superano il 97% di
accuratezza per token, un valore da interpretare con prudenza, perché gran
parte delle parole di un testo si etichetta correttamente anche senza guardare
il contesto.

`````

Un'etichetta grammaticale serve, oggi, ad almeno tre scopi. Il primo è la
lemmatizzazione, che abbiamo incontrato nella {doc}`cassetta degli attrezzi
<strumenti-classici>`: ricondurre una parola alla forma con cui la si cerca nel
vocabolario, il suo *lemma*. Per «porta», ad esempio, le forme di dizionario
sono due, e per scegliere fra le due bisogna sapere prima se la parola è un
nome (e allora il lemma è *porta*) o un verbo (e allora il lemma è *portare*).

L'etichetta serve poi alla sintesi vocale, cioè ai programmi che leggono un
testo ad alta voce: è il percorso inverso del riconoscimento vocale, e ha una
{doc}`sezione sua </SpeechRecognition/sintesi-vocale>` nel capitolo sul
parlato. Davanti ad «ancora» un lettore automatico deve scegliere fra *àncora*
e *ancóra*, e a decidere l'accento giusto è la categoria grammaticale.

Serve infine all’analisi sintattica: le etichette POS sono il materiale di
partenza da cui si ricostruisce la struttura della frase, tema della
{doc}`sezione sulla sintassi <struttura-frase>`.

## Chi, dove, quando: le entità nominate

Il secondo compito è il riconoscimento di entità nominate, la cui sigla, NER,
è nata alle *Message Understanding Conference* degli anni Novanta. Il compito
consiste nell'individuare nel testo persone, luoghi e organizzazioni, oltre a
date, cifre e importi. Nella frase «Enrico Fermi nacque a Roma nel 1901», ad
esempio, un sistema NER etichetta *Enrico Fermi* come persona, *Roma* come
luogo e *1901* come data.

Il NER serve ogni volta che da una grande quantità di testo si devono ricavare
informazioni strutturate: chi è nato dove e quando, quale azienda ne ha
acquistata un'altra, quali farmaci compaiono in una cartella clinica. È anche
il primo passo per rendere anonimo un documento, perché per cancellare i nomi
di persona bisogna prima sapere quali parole lo sono.

A prima vista il problema sembra diverso dal POS tagging. Là si assegna
un'etichetta a ogni parola, qui si devono ritagliare dei *segmenti*: «Enrico
Fermi» è un'entità sola, lunga due parole.

Il NER si riconduce però alla forma già nota grazie allo **schema BIO**:
[invece di indicare dove comincia e dove finisce un segmento, si assegna
un'etichetta a ogni parola]{.pt-matita}. L'etichetta dice se in quella parola
un segmento *comincia*, se un segmento già iniziato *continua*, oppure se la
parola sta *fuori* da ogni segmento. Le tre lettere del nome sono le iniziali
delle tre parole inglesi corrispondenti (*begin*, *inside*, *outside*).

Lo schema nasce nel 1995 con il lavoro di Lance Ramshaw e Mitchell Marcus sui
segmenti di frase, in cui il segnale di inizio compariva soltanto quando
serviva a separare un'entità da quella immediatamente precedente. Nella
versione oggi più diffusa il segnale si mette all'inizio di ogni entità, anche
dove non sarebbe necessario: compare quindi più spesso, ma permette di
interpretare l'etichetta di ogni parola senza guardare quelle precedenti.

`````{tab} Elementare

Hai tre evidenziatori colorati: giallo per le persone, azzurro per i luoghi,
verde per le date. Gli evidenziatori però li ha in mano una persona all'altro
capo del telefono, e tu devi dettarle, parola per parola, dove passare. Ti
bastano tre segnali: «qui comincio un'evidenziatura gialla», «qui la
continuo», «qui la penna è sollevata». Sulla frase di Fermi la dettatura è
questa: *Enrico* = comincio-giallo, *Fermi* = continuo-giallo, *nacque, a* =
penna su, *Roma* = comincio-azzurro, *nel* = penna su, *1901* =
comincio-verde.

La distinzione fra «comincio» e «continuo» può sembrare pignola, ma è
indispensabile. In «il faccia a faccia Mattarella Macron», due
«comincio-giallo» di fila dicono che le persone sono *due*; un «comincio»
seguito da un «continuo» direbbe che la persona è una sola, un
improbabile signor Mattarella Macron.

I segnali «comincio» e «continuo» indicano anche il colore, e così i segnali
diversi diventano sette: due per ciascuno dei tre evidenziatori, più la penna
sollevata, che è una sola perché fuori dalle evidenziature non c'è nessun
colore. Con un quarto evidenziatore sarebbero nove: due per colore, più uno.

C'è però una cosa che questi segnali non permettono di dettare:
un'evidenziatura dentro un'altra. Supponi di avere un quarto colore per le
organizzazioni: in «l'Università di Roma» tutta l'università andrebbe
evidenziata in quel colore, e «Roma», che ne fa parte, in azzurro. Ogni parola
però riceve un segnale solo, e si può evidenziare l'università oppure
Roma, non tutte e due. Per questo nelle raccolte di testi annotati si sceglie
di solito l'evidenziatura più grande.

`````

`````{tab} Superiore

Lo schema BIO riduce l'estrazione di segmenti a un'etichettatura per token.
Per ogni tipo di entità $X$ si definiscono due etichette, `B-X` (*begin*,
primo token del segmento) e `I-X` (*inside*, token successivi del segmento),
più un'unica etichetta `O` (*outside*) per i token esterni a ogni entità. Con
$K$ tipi di entità il tagset conta $2K + 1$ etichette. La frase di
Fermi diventa:

> Enrico/`B-PER` Fermi/`I-PER` nacque/`O` a/`O` Roma/`B-LOC` nel/`O`
> 1901/`B-DATE`

È la marca `B` a rendere lo schema invertibile, cioè a permettere di
ricostruire i segmenti a partire dalle etichette: senza di essa due entità
adiacenti dello stesso tipo si fonderebbero in una sola. Ad esempio, la
sequenza `B-PER B-PER` codifica due persone consecutive, mentre `B-PER I-PER`
codifica una sola entità di due token.

Esistono due varianti dello schema, spesso confuse fra loro, che differiscono
proprio nell'uso della `B`. Nello schema originale del 1995, oggi chiamato
**IOB1**, la `B` compariva soltanto quando un segmento seguiva immediatamente
un altro segmento dello stesso tipo, cioè soltanto dove serviva a separarli.
Con IOB1 la frase di Fermi si etichetta `I-PER I-PER`, e non `B-PER I-PER`: la
`B` serve soltanto a garantire l'invertibilità.

La variante oggi più diffusa è **IOB2**, introdotta da Adwait Ratnaparkhi nel
1998 e confrontata sistematicamente con le altre da Tjong Kim Sang e Veenstra
nel 1999. IOB2 colloca la `B` all'inizio di ogni segmento, senza eccezioni.
Questa scelta richiede un'etichetta in più dove non sarebbe necessaria, ma
rende la codifica di ogni token indipendente dal contesto precedente, e
semplifica così sia l'annotazione sia l'apprendimento. IOB2 è la convenzione
adottata nell'esempio di Fermi e in molti corpora recenti. I dati originali del
CoNLL-2003, il corpus di riferimento per il NER inglese e tedesco, adottano
invece IOB1: in quel corpus `B-X` compare solo fra due entità adiacenti dello
stesso tipo, e per questo lo script di valutazione ufficiale interpreta una
`I-X` preceduta da `O` come l'inizio di un'entità.

Esistono anche varianti più ricche, come BIOES, che aggiunge etichette
esplicite per la fine di un segmento e per le entità formate da un solo token.
L'idea però non cambia: una volta ridotto il NER a un'etichetta per token,
qualunque modello di etichettatura di sequenze (HMM, CRF, BiLSTM, Transformer)
può affrontarlo, a una condizione.

La condizione è che le entità siano piatte e non sovrapposte. Un'entità
contenuta in un'altra («Università di Roma» contiene «Roma») non si può
rappresentare in uno schema che assegna una sola etichetta a ogni token, e
infatti i dati del CoNLL-2003 dichiarano che in quel caso, di solito, è
annotata soltanto l'entità più esterna.

`````

## Gli HMM: stati nascosti e osservazioni

Come si insegna a una macchina a etichettare? La risposta classica, al centro
della stagione statistica dell'NLP, è un modello dal nome che intimidisce e
dall'idea semplice: l’**Hidden Markov Model** (HMM, modello di Markov
nascosto). Il nome si spiega una parola alla volta. *Markov* è il matematico
russo che nella {doc}`sezione sui modelli n-gram <modelli-ngram>` contava le
lettere dell’*Onegin*, e il suo nome richiama l'ipotesi di Markov: ciò che
accade adesso dipende soltanto da ciò che è accaduto subito prima. *Model*
vuol dire modello, perché si tratta di una descrizione semplificata del modo in
cui nasce una frase.

C'è infine *hidden*, nascosto, che è l'aggettivo più importante: [le categorie
grammaticali non si vedono mai, perché sulla pagina ci sono soltanto
parole]{.pt-matita}, eppure sono proprio le categorie a determinare quali
parole compaiono e in quale ordine.

`````{tab} Elementare

La tenda del palcoscenico resta chiusa per tutta la recita, e in platea
arrivano soltanto le battute degli attori. Gli attori sono le *categorie
grammaticali*, e si danno il cambio in scena secondo abitudini precise: dopo
l'ARTICOLO entra quasi sempre il NOME, diciamo 7 volte su 10, e raramente il
VERBO. Ogni attore ha inoltre il suo copione di parole tipiche: quando in scena
c'è l'ARTICOLO senti «la», «il», «un»…

Un HMM è questo teatro, descritto da due libretti di abitudini: il primo dice
*chi cede la scena a chi*, il secondo *chi dice che cosa*. Entrambi si imparano
contando le occorrenze su migliaia di frasi già etichettate a mano. Etichettare
una frase nuova richiede allora un ragionamento da detective: dopo aver sentito
le battute «la porta cigola», quale successione di attori dietro la tenda le
spiega meglio? La certezza non c'è, perché «porta» potrebbe pronunciarla sia il
NOME sia il VERBO, ma puoi calcolare quale storia è più probabile, ed è quella
che scrivi.

Che cosa succede se in platea arriva una battuta che nessun copione contiene,
come «googlare»? Secondo i conteggi nessun attore l'ha mai pronunciata, e
qualunque storia che la contenga avrebbe probabilità zero. Per questo i
sistemi reali hanno un copione di riserva, che indovina l'attore dalla fine
della parola (*-are* fa pensare a un verbo) e dalla maiuscola.

`````

`````{tab} Superiore

Un HMM per il tagging ha come stati nascosti le etichette $t_1, \dots, t_n$ e
come osservazioni le parole $w_1, \dots, w_n$. Il modello è definito da due
ipotesi: ogni etichetta dipende soltanto dalla precedente (catena di Markov del
primo ordine), e ogni parola dipende soltanto dalla propria etichetta. Ne segue
che la probabilità congiunta si fattorizza in

$$
P(t_1, \dots, t_n,\; w_1, \dots, w_n)
= \prod_{i=1}^{n} P(t_i \mid t_{i-1})\, P(w_i \mid t_i),
$$

dove $P(t_i \mid t_{i-1})$ sono le probabilità di **transizione** fra
etichette, con $t_0$ simbolo convenzionale di inizio frase, e $P(w_i \mid
t_i)$ sono le probabilità di **emissione** delle parole. Entrambe si stimano
come frequenze relative su un corpus annotato, $P(t_i \mid t_{i-1}) =
C(t_{i-1}, t_i)/C(t_{i-1})$ e $P(w \mid t) = C(t, w)/C(t)$, dove $C$ conta le
occorrenze.

Si noti che una parola mai vista in addestramento ha $P(w \mid t) = 0$ per ogni
$t$, e annullerebbe la probabilità di qualunque sequenza la contenga.
Per questo i tagger reali trattano le parole sconosciute con un modello a
parte, basato sulle ultime lettere e sulla maiuscola, come in TnT
{cite}`brants2000tnt`.

Etichettare una frase vuol dire cercare la sequenza di stati più probabile
date le parole,

$$
\hat{t}_{1:n} = \arg\max_{t_{1:n}} P(t_{1:n} \mid w_{1:n})
= \arg\max_{t_{1:n}} P(t_{1:n}, w_{1:n}),
$$

dove la seconda uguaglianza segue dalla regola di Bayes, perché il
denominatore $P(w_{1:n})$ non dipende dalle etichette. Il testo di
riferimento resta il tutorial di Rabiner {cite}`rabiner1989tutorial`.

`````

L'HMM, del resto, non è nato per la grammatica. L'articolo che lo ha reso
celebre, pubblicato nel 1989 da Lawrence Rabiner {cite}`rabiner1989tutorial`,
riguarda il riconoscimento del parlato. In quell'ambito gli stati nascosti
sono i fonemi, i suoni elementari della lingua, quelli che distinguono
«pane» da «cane».

Le osservazioni sono vettori di numeri estratti dal segnale acustico a
intervalli di pochi millesimi di secondo, e misurano per esempio come l'energia
del suono si distribuisce fra le frequenze basse e quelle alte. La sequenza di
fonemi più probabile si calcola con l'algoritmo di Viterbi, lo stesso che serve
ad assegnare le categorie alle parole. Per circa trent'anni gli HMM sono stati
il modello dominante della trascrizione automatica, e li ritroveremo nel
{doc}`capitolo sul riconoscimento del parlato </SpeechRecognition/overview>`.

## Viterbi, o l'arte di non provarle tutte

Resta un problema pratico: *trovare* la sequenza di etichette più probabile.
Per capire dove sta la difficoltà contiamo le sequenze possibili. Per la prima
parola si può scegliere fra 17 categorie; per ciascuna di queste scelte la
seconda parola ne offre altre 17, e le combinazioni sono già $17 \times 17$.
Con venti parole le combinazioni diventano $17^{20}$, cioè circa quattro
milioni di miliardi di miliardi, e nessun computer riuscirebbe a esaminarle
tutte.

La soluzione sfrutta una proprietà che il modello ha per costruzione: ogni
etichetta dipende soltanto da quella immediatamente precedente, e non da tutte
quelle che vengono prima. È l'ipotesi di Markov, ed è il motivo per cui questi
modelli si dicono «a catena»: come in una catena, ogni anello è collegato
soltanto al precedente e al successivo.

In che modo questa proprietà semplifica il calcolo? Arrivati alla parola 12,
non serve ricordare l'intera sequenza precedente: [basta sapere, per ciascuna
delle 17 categorie possibili, quale sia il cammino migliore che la raggiunge
alla parola 11]{.pt-matita}. Tutti gli altri cammini si possono scartare,
perché non influenzeranno le scelte successive. Questo procedimento, che
calcola una sola volta ogni risultato parziale e lo conserva per i passi
seguenti, si chiama programmazione dinamica; lo abbiamo già incontrato con la
griglia della distanza di edit nella {doc}`cassetta degli attrezzi
<strumenti-classici>`.

L'algoritmo che applica qui la programmazione dinamica porta il nome di Andrew
Viterbi {cite}`viterbi1967error`, nato Andrea a Bergamo nel 1935 ed emigrato da
bambino negli Stati Uniti. Viterbi lo propose nel 1967, non per la grammatica
ma per decodificare segnali alterati dai disturbi di un canale di
trasmissione, e in seguito lo stesso algoritmo è entrato nei telefoni
cellulari di mezzo mondo.

Svolgiamo i calcoli per intero su un modello giocattolo, con tre categorie
indicate dalle sigle di Universal Dependencies: `DET` (l'articolo), `NOUN` (il
nome) e `VERB` (il verbo). La frase è «la porta cigola», in cui «porta» ha la
stessa ambiguità che aveva nella frase d'apertura. I numeri delle due tabelle di
probabilità sono inventati per l'esempio, e sono scelti tondi perché i calcoli
si possano rifare a mente; in un sistema reale verrebbero dai conteggi su un
corpus già etichettato.

La prima tabella, che dice quale categoria segue quale, contiene le
probabilità di transizione $P(t_i \mid t_{i-1})$. Si legge riga per riga: la
riga «inizio frase» dice che sei frasi su dieci cominciano con un articolo, tre
con un nome e una con un verbo; la riga `DET` dice che dopo un articolo arriva
un nome sette volte su dieci, un verbo due volte e un altro articolo una volta.

| categoria precedente ↓, successiva → | `DET` | `NOUN` | `VERB` |
|---|---|---|---|
| inizio frase | 0,6 | 0,3 | 0,1 |
| `DET` | 0,1 | 0,7 | 0,2 |
| `NOUN` | 0,2 | 0,3 | 0,5 |
| `VERB` | 0,4 | 0,4 | 0,2 |

La seconda tabella dice con quali parole si presenta ciascuna categoria, e
contiene le probabilità di emissione $P(w_i \mid t_i)$; il nome viene dall'idea
che ogni categoria «emetta» le proprie parole:

| categoria ↓ | emette «la» | emette «porta» | emette «cigola» |
|---|---|---|---|
| `DET` | 0,5 | 0 | 0 |
| `NOUN` | 0 | 0,2 | 0 |
| `VERB` | 0 | 0,2 | 0,3 |

Nessuna riga della seconda tabella ha somma uno, e non si tratta di un errore:
la probabilità che manca va a tutte le altre parole della lingua, che in
questo esempio non compaiono. Inoltre il modello giocattolo ha tre sole
categorie, e fra queste non c'è il pronome: qui soltanto l'articolo può
emettere «la», mentre nell'italiano reale, come in «La vecchia porta la
sbarra», «la» potrebbe essere anche un pronome.

C'è infine un punto delicato: la parola «porta», da sola, *non decide* la
categoria, perché il nome e il verbo la emettono con la stessa probabilità,
0,2 e 0,2. La {numref}`fig-viterbi-traliccio` mostra il **traliccio**
(*trellis*), che ha una colonna per ogni parola e una casella per ogni
categoria, insieme a tutti i cammini che l'algoritmo valuta.

```{figure} ../figures/viterbi-traliccio.svg
:name: fig-viterbi-traliccio
:alt: Traliccio di Viterbi per la frase «la porta cigola» con tre stati DET, NOUN e VERB per colonna. Il cammino ottimo DET, NOUN, VERB è in terracotta con le probabilità parziali 0,30, 0,042 e 0,0063; il cammino alternativo che passa da VERB su «porta» è in grigio; i cammini a probabilità zero sono tratteggiati.
:width: 100%

Il traliccio di Viterbi su «la porta cigola»: in ogni casella sopravvive
soltanto il migliore dei cammini che vi arrivano, e alla fine si risale
all'indietro lungo il cammino in terracotta. Nel disegno π indica le
probabilità di cominciare la frase con ciascuna categoria (la riga «inizio
frase» della prima tabella), e $v_1$, $v_2$, $v_3$ indicano i punteggi delle
caselle, uno per parola.
```

`````{tab} Elementare

Un navigatore deve attraversare tre incroci, uno per parola, e a ogni incrocio
sceglie fra tre corsie, una per categoria.

Al primo incrocio, «la», è aperta una sola corsia, perché soltanto l’articolo
può dire «la». Il navigatore ci entra con un punteggio di
$0{,}6 \times 0{,}5 = 0{,}30$: sei frasi su dieci cominciano con un articolo,
e una volta su due quell’articolo è «la».

Al secondo incrocio, «porta», le corsie aperte sono due, il nome e il verbo.
Nella corsia del nome si entra con $0{,}30 \times 0{,}7 \times 0{,}2 = 0{,}042$:
il punteggio precedente, moltiplicato per le sette volte su dieci in cui dopo
un articolo arriva un nome e per le due volte su dieci in cui quel nome è
«porta». Per la corsia del verbo il calcolo è lo stesso,
$0{,}30 \times 0{,}2 \times 0{,}2 = 0{,}012$. La parola non favorisce nessuna
delle due corsie, 0,2 e 0,2: a fare la differenza è la strada da cui si
arriva, 0,7 contro 0,2.

Al terzo incrocio, «cigola», è aperta soltanto la corsia del verbo, ma ci si
arriva da due strade. Il navigatore prima confronta le due strade, e solo dopo
moltiplica per la probabilità che il verbo dica «cigola»: quel fattore è lo
stesso per entrambe, e non cambia la classifica. Dal nome il punteggio è
$0{,}042 \times 0{,}5 = 0{,}021$, dal verbo $0{,}012 \times 0{,}2 = 0{,}0024$.
Il navigatore tiene la prima strada e scarta l’altra per sempre: da quel punto
in avanti le due strade hanno davanti le stesse identiche possibilità, e quella
entrata con il punteggio più basso non può più recuperare. Infine moltiplica
per lo $0{,}3$ con cui un verbo dice «cigola», e all'ultimo incrocio il
punteggio è $0{,}0063$.

Per ogni strada tenuta il navigatore aveva annotato da dove arrivava. Ora
rilegge gli appunti all’indietro, verbo ← nome ← articolo, e ottiene
l'etichettatura della frase: *la*/articolo *porta*/nome *cigola*/verbo.

Con tre parole e tre corsie i percorsi si contano sulle dita. Con 17 categorie
e 20 parole i percorsi interi sarebbero quei quattro milioni di miliardi di
miliardi, ma gli incroci restano 20, con 17 corsie ciascuno: 17 × 20 = 340
corsie in tutto. Per ogni corsia bastano poche moltiplicazioni, e il
navigatore trova comunque, con certezza, il percorso migliore in assoluto.

Sulle frasi lunghe, però, i punteggi diventano inutilizzabili. Ogni incrocio
moltiplica il punteggio per un numero minore di uno, e il punteggio
rimpicciolisce in fretta: 0,30, poi 0,042, poi 0,0063, e dopo la virgola gli
zeri si accumulano. Per scrivere il punteggio il navigatore dispone di un
numero fisso di cifre, come un computer, e dopo qualche decina di incroci gli
resta soltanto zero. Due percorsi diversi finiscono così segnati con lo stesso
zero, e non si può più stabilire quale sia il migliore. Il rimedio è cambiare
unità di misura: invece di moltiplicare i punteggi si contano gli zeri dopo la
virgola, che a ogni incrocio si sommano senza difficoltà, e alla fine vince il
percorso che ne ha di meno.

Esiste anche un secondo navigatore, che a ogni incrocio, invece di tenere la
strada migliore, somma i punteggi di tutte le strade che vi arrivano. A
«cigola» ottiene $0{,}0063 + 0{,}0024 \times 0{,}3 = 0{,}0063 + 0{,}00072 =
0{,}00702$. Il primo addendo è il punteggio della strada migliore, che contiene
già il fattore di «cigola»; il secondo è quello della strada scartata. Questo
numero è la probabilità della frase, sommata su tutte le strade che la possono
produrre, e la strada migliore ne copre circa nove decimi.

Se il secondo navigatore ripete il calcolo anche dalla fine verso l'inizio, i
due calcoli insieme dicono, per ogni parola, quanto è probabile ciascuna
categoria tenendo conto di tutte le strade.

Questi due calcoli servono quando non ci sono frasi etichettate a mano su cui
contare le abitudini dei due libretti. Si parte allora da due libretti scritti
a caso, si usano le probabilità date da quei due calcoli al posto dei
conteggi, e si ripete. A ogni ripetizione i libretti spiegano le frasi almeno
quanto prima, di solito un po’ meglio, finché smettono di migliorare, e non è
detto che si fermino sui libretti migliori in assoluto. Per le parti del
discorso, però, i libretti imparati in questo modo funzionano peggio di quelli
contati su frasi etichettate, e conviene etichettarne a mano il più possibile.

`````

`````{tab} Superiore

Definiamo $v_i(s)$ come la probabilità del cammino migliore che arriva allo
stato $s$ dopo aver generato le prime $i$ parole. L'algoritmo di Viterbi la
calcola per ricorrenza:

$$
v_1(s) = \pi_s \, P(w_1 \mid s),
\qquad
v_i(s) = \max_{s'} \big[\, v_{i-1}(s')\, P(s \mid s') \,\big]\, P(w_i \mid s),
$$

dove $\pi_s$ è la probabilità iniziale dello stato $s$ e $s'$ varia su tutti
gli stati al passo precedente. Un **retropuntatore**
$\psi_i(s) = \arg\max_{s'} v_{i-1}(s')\, P(s \mid s')$ memorizza lo stato da
cui proviene il massimo. Sul modello giocattolo la tabella dei massimi è la
seguente:

| stato | «la» | «porta» | «cigola» |
|---|---|---|---|
| `DET` | **0,30** | 0 | 0 |
| `NOUN` | 0 | **0,042** ← `DET` | 0 |
| `VERB` | 0 | 0,012 ← `DET` | **0,0063** ← `NOUN` |

Al termine si sceglie lo stato finale con $v_n$ massimo (qui `VERB`, con
$0{,}0063$) e si segue $\psi$ a ritroso, ottenendo `DET` → `NOUN` → `VERB`.
Il cammino alternativo completo `DET` → `VERB` → `VERB` vale
$0{,}012 \times 0{,}2 \times 0{,}3 = 0{,}00072$: quasi nove volte meno.

Detto $T$ il numero di etichette possibili, il costo dell'algoritmo è
$O(n\,T^2)$, perché per ognuna delle $n$ parole e per ognuno dei $T$ stati si
calcola un massimo su $T$ predecessori, mentre la forza bruta deve esaminare
$O(T^n)$ cammini. Con $T = 17$ e $n = 20$ servono poche migliaia di operazioni
al posto di $10^{24}$. L'algoritmo garantisce inoltre l'ottimo globale, a
differenza della *beam search* della {doc}`traduzione <seq2seq-traduzione>`,
che è un'euristica. In pratica, per evitare l'underflow, si lavora con i
logaritmi e si somma invece di moltiplicare.

Se si sostituisce il massimo con una somma, la stessa ricorrenza diventa
l’**algoritmo forward**,
$\alpha_i(s) = \sum_{s'} \alpha_{i-1}(s')\,P(s \mid s')\,P(w_i \mid s)$, che
dà $P(w_{1:n}) = \sum_s \alpha_n(s)$ con lo stesso costo $O(n\,T^2)$. Sul
modello giocattolo $P(w_{1:3}) = 0{,}0063 + 0{,}00072 = 0{,}00702$, e il
cammino di Viterbi ne raccoglie circa il $90\%$.

All'algoritmo forward si affianca la ricorrenza speculare all'indietro,
$\beta_i(s) = \sum_{s'} P(s' \mid s)\,P(w_{i+1} \mid s')\,\beta_{i+1}(s')$ con
$\beta_n(s) = 1$, e le due insieme danno le probabilità a posteriori
$P(t_i = s \mid w_{1:n}) = \alpha_i(s)\,\beta_i(s) / P(w_{1:n})$. La
combinazione delle due ricorrenze prende il nome di **forward-backward**.

Il forward-backward serve quando i conteggi non si possono fare. In assenza di
un corpus annotato si usa l'algoritmo di Baum–Welch, un caso particolare
dell'EM. Come conteggi attesi delle emissioni prende quelle probabilità a
posteriori e, per le transizioni, usa le probabilità a coppie

$$
\xi_i(s', s) = \frac{\alpha_i(s')\,P(s \mid s')\,P(w_{i+1} \mid s)\,
\beta_{i+1}(s)}{P(w_{1:n})},
$$

e da un'iterazione all'altra non fa mai diminuire la verosimiglianza, finché
non raggiunge un punto stazionario, di norma un massimo locale
{cite}`rabiner1989tutorial`.

Per il POS tagging, però, una verosimiglianza più alta non implica
un'accuratezza più alta. Merialdo osserva che le iterazioni di Baum–Welch su
testo non annotato, a partire da un modello stimato su frasi annotate, in
genere peggiorano l'etichettatura, tranne quando le frasi annotate sono
pochissime {cite}`merialdo1994tagging`. Per questo i tagger si stimano su
corpora annotati, e Baum–Welch serve soprattutto dove l'annotazione manca, come
nel riconoscimento del parlato.

Nell'algoritmo forward l'underflow si evita in un altro modo, riscalando le
$\alpha_i$ a ogni passo: passare ai logaritmi, come in Viterbi, non basta,
perché il logaritmo di una somma non è una somma.

`````

Un HMM è un modello *generativo*: stima la probabilità congiunta $P(t, w)$ di
etichette e parole, cioè descrive come etichette e parole nascono insieme. Dal
2001 gli si affiancano i **Conditional Random Field** (CRF, alla lettera «campi
casuali condizionati») {cite}`lafferty2001conditional`, che sono modelli
*discriminativi*: stimano direttamente $P(t \mid w)$, la probabilità delle
etichette date le parole, e vengono addestrati soltanto a scegliere
l'etichetta giusta. È la stessa distinzione che separa Naive Bayes dalla
regressione logistica nella {doc}`sezione sulla classificazione
<classificazione-testo>`, applicata alle sequenze invece che ai documenti.

Il vantaggio è che un CRF, poiché non deve spiegare come nascono le parole, può
sfruttare indizi che un HMM non sa usare: la maiuscola iniziale, le ultime tre
lettere della parola, la presenza di un trattino, le parole vicine. Per anni i
CRF sono stati il modello di riferimento per il NER, e per trovare la sequenza
migliore usano anch'essi l'algoritmo di Viterbi.

`````{tab} Elementare

Fra l'HMM e il CRF c'è stato un modello intermedio, il MEMM, che sapeva già
usare gli indizi ma giudicava il percorso un incrocio alla volta. A ogni
incrocio il navigatore del MEMM sceglie come un classificatore qualunque, e le
probabilità delle sue scelte hanno somma uno: ha un punto intero da distribuire
fra le strade che escono da quell'incrocio, e guarda la parola soltanto per
decidere come distribuirlo.

Il difetto si vede a un incrocio con una sola uscita: quella strada riceve per
forza il punto intero, qualunque parola arrivi, e nemmeno una parola che
gridasse «qui c'è un errore» cambierebbe qualcosa. Nell'HMM questo non
succede, perché la parola entra nel calcolo come un voto a parte; l'HMM, però,
non sa usare gli indizi.

Un CRF, invece, aspetta la fine del percorso. Assegna un punteggio a ogni
percorso intero, sommando quanto ogni etichetta si accorda con le parole (una
maiuscola all'inizio, una desinenza in *-mente*) e quanto si accorda con
l'etichetta che la precede; solo alla fine divide per la somma dei punteggi di
tutti i percorsi possibili. Quella somma sembra impossibile da calcolare,
perché i percorsi sono miliardi di miliardi, ma la calcola il secondo
navigatore, quello che somma invece di scegliere, sullo stesso traliccio. In
questo modo un percorso intero può valere poco anche se a ogni suo incrocio la
strada era obbligata.

Il punteggio di un CRF dipende da pesi, che dicono quanto conta ciascun indizio
e ciascun accostamento fra due etichette. Per addestrarlo si cercano i pesi che
rendono più probabili i percorsi corretti degli esempi, e questa ricerca ha una
sola cima, senza cime false su cui fermarsi per errore. Nella versione con le
reti neurali, una rete ricorrente che legge nei due sensi (come quella che
nella traduzione leggeva la frase di partenza) calcola i punteggi fra parole ed
etichette. La rete viene addestrata insieme a tutto il resto, e al CRF restano
come pesi propri soltanto quelli fra un'etichetta e la successiva; con la rete,
però, la cima unica non è più garantita.

`````

`````{tab} Superiore

Un CRF a catena lineare modella direttamente la distribuzione condizionata,

$$
P(t_{1:n} \mid w_{1:n}) = \frac{1}{Z(w_{1:n})}
\exp\Big(\sum_{i=1}^{n} \theta^{\top}\mathbf{f}(t_{i-1}, t_i, w_{1:n}, i)\Big),
$$

$$
Z(w_{1:n}) = \sum_{t'_{1:n}} \exp\Big(\sum_{i=1}^{n} \theta^{\top}\mathbf{f}(t'_{i-1}, t'_i, w_{1:n}, i)\Big),
$$

dove $\mathbf{f}$ è un vettore di caratteristiche che possono dipendere
dall'intera frase (maiuscola, suffissi, parole vicine) e $\theta$ è il vettore
dei loro pesi. La normalizzazione è **globale**: $Z$ somma su tutte le $T^n$
sequenze, e si calcola con l'algoritmo forward in $O(n\,T^2)$. È questa
proprietà a distinguere il CRF dai **MEMM** (*maximum-entropy Markov model*)
{cite}`mccallum2000maximum`, che lo precedono e normalizzano passo per passo.
In un MEMM, per ogni stato, le probabilità $P(t_i \mid t_{i-1}, w_{1:n})$ dei
successori hanno somma uno, qualunque sia la parola; ne segue che uno stato con
un solo successore non può che passare a quello, e che uno stato con pochi
successori di fatto ignora l'osservazione. Lafferty e colleghi chiamano questo
difetto *label bias*, e la normalizzazione globale del CRF lo elimina
{cite}`lafferty2001conditional`.

L'addestramento massimizza la log-verosimiglianza condizionata, che è concava
in $\theta$. Il suo gradiente è la differenza fra i conteggi empirici delle
caratteristiche e i loro conteggi attesi sotto il modello, che si calcolano con
il forward-backward. La decodifica si fa ancora con l'algoritmo di Viterbi,
applicato ai punteggi $\theta^\top\mathbf{f}$.

Nella versione neurale le caratteristiche di emissione sono prodotte da una
BiLSTM, addestrata insieme alle transizioni sulla stessa log-verosimiglianza
condizionata {cite}`huang2015bidirectional`. Al CRF restano come parametri
propri soltanto le transizioni fra etichette, e la concavità, che valeva a
caratteristiche fissate, si perde. Lample e colleghi completano l'ingresso
della BiLSTM con una rappresentazione di ogni parola costruita a partire dai
suoi caratteri {cite}`lample2016neural`. Un livello di punteggi di transizione
addestrato sulla verosimiglianza della frase intera, sopra una rete neurale,
compariva già nel lavoro di Collobert e colleghi {cite}`collobert2011natural`,
che per il NER usavano una rete con una finestra fissa di parole invece di una
rete ricorrente.

`````

## La via neurale: una BiLSTM per etichettare

Come si usano, allora, le reti ricorrenti? Nella {doc}`sezione sulla
traduzione <seq2seq-traduzione>` abbiamo stabilito una regola: la lettura
bidirezionale si può usare solo per *capire* un testo che esiste già per
intero, non per generarlo. [L'etichettatura è il caso ideale: la frase è
disponibile per intero, e per decidere l'etichetta di «porta» servono sia le
parole che la precedono sia quelle che la seguono]{.pt-matita} («la porta
cigola» contro «la porta a scuola»).

Un etichettatore neurale minimo (un **tagger**, dall'inglese *tag*, cartellino)
ha tre componenti, tutti già incontrati. Il primo è uno strato di embedding,
che trasforma ogni parola nel suo vettore. Il secondo è una LSTM
bidirezionale, che per ogni parola produce uno stato dipendente dall'intera
frase: 128 numeri per direzione, 256 in tutto. Il terzo è uno strato lineare,
che trasforma quello stato in 17 punteggi, uno per etichetta.
A ogni parola si assegna l'etichetta con il punteggio più alto.

```python
import torch
from torch import nn

class TaggerBiLSTM(nn.Module):
    def __init__(self, vocab=10000, num_tag=17, dim=64, hidden=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)   # parola -> vettore
        self.lstm = nn.LSTM(dim, hidden, batch_first=True,
                            bidirectional=True)     # legge nei due sensi
        self.out = nn.Linear(2 * hidden, num_tag)   # un logit per etichetta

    def forward(self, x, lunghezze):  # lunghezze: parole vere per frase
        e = self.embedding(x)      # (batch, lunghezza, dim)
        p = nn.utils.rnn.pack_padded_sequence(
            e, lunghezze.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(p)        # ogni direzione legge solo la sua frase
        h, _ = nn.utils.rnn.pad_packed_sequence(
            h, batch_first=True, total_length=x.size(1))
        return self.out(h)         # logit per OGNI parola, non solo l'ultima
```

La differenza rispetto al classificatore di sentiment dei {doc}`modelli di
sequenza <modelli-sequenza>` sta nell'uscita: là si teneva soltanto l'ultimo
stato (`h[:, -1]`) e si produceva un'etichetta per frase, qui si tengono tutti
gli stati e si produce un'etichetta per parola.

La misura dell'errore è quella di sempre, la cross-entropia, che dice quanto la
previsione si discosta dall'etichetta giusta; qui però si applica parola per
parola, e con un accorgimento. Le frasi di un mini-batch hanno lunghezze
diverse, e per pareggiarle si riempiono le più corte con caselle vuote, il
*padding*. Queste caselle vanno escluse dal calcolo della perdita, altrimenti
la rete imparerebbe anche da posizioni in cui non c'è nessuna parola. In
PyTorch se ne occupa la funzione di perdita stessa, `CrossEntropyLoss`: salta
le caselle la cui etichetta vale `-100`, il valore convenzionale che significa
«questa casella non conta», e basta scriverlo nelle etichette del riempimento.

Escludere le caselle vuote dalla perdita, però, non basta. La LSTM che legge
all'indietro comincia dall'ultima casella, quindi attraversa il riempimento
prima di arrivare alle parole vere, e l'etichetta di «porta» cambierebbe con il
numero di caselle vuote in coda. Per questo, prima della LSTM, il mini-batch si
impacchetta con `nn.utils.rnn.pack_padded_sequence`, passando le lunghezze
vere, e dopo la LSTM si srotola con `pad_packed_sequence`: in questo modo
ciascuna direzione legge soltanto la propria frase, come avviene nel metodo
`forward` del tagger. Lo schema del ciclo di addestramento è il seguente:

```{code-block} python
:class: pt-non-eseguibile

modello = TaggerBiLSTM()
perdita = nn.CrossEntropyLoss(ignore_index=-100)  # -100 = padding da ignorare

# frasi: (batch, lunghezza), indici di parole; tag: stessa forma, -100 sul
# padding; lunghezze: (batch,), quante parole vere ha ciascuna frase
logits = modello(frasi, lunghezze)         # (batch, lunghezza, 17)
loss = perdita(logits.reshape(-1, 17),     # una riga per token
               tag.reshape(-1))            # un'etichetta per token
loss.backward()                            # poi optimizer.step(), come sempre
```

Questo modello ha però un limite: sceglie le etichette in modo indipendente
l'una dall'altra, senza guardare che cosa ha deciso per la parola precedente.
Possono quindi comparire successioni che nello schema BIO dell'esempio di Fermi
non hanno senso, come un `I-PER` (dentro una persona) subito dopo una `O`
(fuori da ogni entità). Per evitarle si aggiunge in cima uno strato CRF
{cite}`huang2015bidirectional`. I punteggi fra parole ed etichette sono quelli
della BiLSTM, quelli fra un'etichetta e la successiva sono parametri propri
dello strato, e la decodifica con Viterbi sceglie la sequenza migliore nel suo
insieme. Questa decodifica può anche escludere del tutto le successioni
vietate: basta un punteggio $-\infty$ sulla transizione da `O` a `I-PER`.

### Vettori che cambiano con la frase: ELMo

Il tagger comincia con un embedding che assegna a ogni parola un solo vettore,
lo stesso in ogni frase, come quelli di word2vec. La BiLSTM deve poi imparare
da capo, sui pochi esempi etichettati, che cosa significa una parola in un
certo contesto. **ELMo**, proposto da Peters e colleghi
{cite}`peters2018deep`, anticipa questo lavoro e lo svolge su testo senza
etichette: addestra una coppia di LSTM come modello di linguaggio nei due
versi, e fornisce al tagger, per ogni parola, un vettore che dipende
dall'intera frase.

`````{tab} Elementare

Nella frase «la partita di calcio è finita tardi» e in «il latte porta calcio
alle ossa» la parola «calcio» è la stessa, e anche il suo vettore di
word2vec è lo stesso. Per ottenere due vettori diversi serve qualcuno che
abbia letto la frase intera. ELMo mette al lavoro due lettori su milioni di
frasi senza nessuna etichetta: il primo legge da sinistra e a ogni parola cerca
di indovinare la successiva, il secondo legge da destra e cerca di indovinare
la precedente.

Per indovinare bene i due lettori devono capire il contesto. Quello che
ciascuno ha in mente quando arriva a «calcio» è una fila di numeri che dipende
dalla parte di frase che ha già letto: per il primo lettore la parte che
precede «calcio», per il secondo quella che segue. Messe una accanto all'altra,
le due file dipendono dall'intera frase.

Il tagger riceve quelle file di numeri come ingresso aggiuntivo, accanto al
proprio embedding, mentre i due lettori restano come sono e non vengono
riaddestrati.

Ogni lettore è formato da più strati, uno sopra l'altro, e ciascuno rielabora
quello che gli passa lo strato inferiore. [Gli strati non sanno le stesse
cose]{.pt-matita}: quelli bassi sono più bravi con la grammatica (che ruolo ha
la parola), quelli alti con il significato (di quale calcio si tratta). Per
questo ogni compito impara quanto prendere da ciascuno strato, e regola anche
una manopola che alza o abbassa il risultato complessivo, come il volume di una
radio.

Questo schema ha due limiti. Il primo è che i lettori sono fermi, e il compito
non può adattarli alle proprie esigenze. Il secondo è che ciascun lettore vede
un solo lato della frase, perché le due letture si incontrano soltanto alla
fine, quando i loro risultati vengono messi uno accanto all'altro.

`````

`````{tab} Superiore

Il modello di linguaggio bidirezionale di ELMo massimizza, su $N$ token,

$$
\sum_{k=1}^{N} \Big[\log p(w_k \mid w_1, \dots, w_{k-1})
+ \log p(w_k \mid w_{k+1}, \dots, w_N)\Big],
$$

con una LSTM per ciascuna direzione e con i parametri della rappresentazione
d'ingresso e della softmax condivisi fra le due. La rappresentazione d'ingresso
è calcolata dai caratteri con una rete convoluzionale; ogni direzione ha
$L = 2$ strati LSTM da 4096 unità, con proiezioni a 512 dimensioni e una
connessione residua fra il primo e il secondo strato. Per il token $k$ si
ottengono così $L + 1$ rappresentazioni $\mathbf{h}_{k,j}$: quella dello strato
d'ingresso, calcolata dai caratteri e condivisa fra le due direzioni, e quelle
dei due strati LSTM, in ciascuno dei quali si concatenano gli stati delle due
direzioni. Il compito usa la loro combinazione

$$
\mathrm{ELMo}_k = \gamma \sum_{j=0}^{L} s_j\, \mathbf{h}_{k,j},
$$

dove i pesi $s_j$ sono normalizzati da una softmax e $\gamma$ è uno scalare;
entrambi si apprendono sul compito, mentre i pesi del modello di linguaggio
restano congelati. Il vettore così ottenuto si concatena all'ingresso del
modello del compito, e in alcuni compiti anche alla sua uscita. Nella maggior
parte dei compiti, prima di congelare il modello di linguaggio, gli autori lo
affinano sul testo del compito, senza etichette: si tratta di un adattamento
al dominio, non del fine-tuning supervisionato di BERT.

L'analisi degli strati rivela una divisione del lavoro: [il primo strato
LSTM è più utile per l'etichettatura grammaticale, il secondo per la
disambiguazione del senso delle parole]{.pt-matita}. Con questo schema ELMo
migliora i risultati su sei compiti diversi: domande e risposte, implicazione
testuale, ruoli semantici, coreferenza, NER e sentiment. Sul NER del
CoNLL-2003, aggiunto a una BiLSTM-CRF, porta la $F_1$ da $90{,}15$ a $92{,}22$
(media su cinque semi), cioè riduce l'errore del 21% in termini relativi; il
miglior risultato precedente era $91{,}93$ {cite}`peters2018deep`.

Con il fine-tuning, sullo stesso insieme di test, BERT-large arriva a
$92{,}8$ {cite}`devlin2019bert`. L'articolo di BERT chiama lo schema di ELMo
approccio *feature-based*, in cui le rappresentazioni pre-addestrate entrano
come ingressi aggiuntivi, per distinguerlo dal *fine-tuning*, in cui si
riaddestra tutto il modello sul compito. Lo stesso articolo critica la
bidirezionalità di ELMo, che definisce una concatenazione superficiale di due
modelli di linguaggio, uno per direzione, addestrati ciascuno sul proprio lato
{cite}`devlin2019bert`. La critica riguarda il modo in cui le due direzioni si
combinano, cioè affiancate alla fine e senza interagire all'interno degli
strati, non l'obiettivo, che le addestra insieme.

`````

BERT {cite}`devlin2019bert` compie il passo che mancava a ELMo. Si prende un
modello già addestrato su grandi quantità di testo non annotato, gli si
aggiunge in cima lo stesso strato lineare per parola del tagger, e si prosegue
l'addestramento di tutti i parametri sul compito, per poche passate sui dati e
con un tasso di apprendimento piccolo.

Questa seconda fase, più breve, si chiama fine-tuning, «rifinitura»: il
modello parte da rappresentazioni della lingua già apprese, e il compito si
impara con i pochi dati etichettati disponibili. La lettura nei due sensi, che
in ELMo richiede due reti affiancate, in BERT avviene all'interno di ogni
strato, perché il suo pre-addestramento nasconde alcune parole e le fa
indovinare dal contesto dei due lati; se ne parla nel {doc}`capitolo sui
Transformer </Transformers/overview>`.

## Misurare bene: token o entità?

Resta un'ultima questione, meno semplice di quanto sembri: come si valuta un
etichettatore? La risposta giusta è diversa per i due compiti.

`````{tab} Elementare

Per le parti del discorso funziona il voto più naturale: quante parole su
cento hanno ricevuto l'etichetta giusta. Bisogna però fare attenzione, perché
questa percentuale può sembrare molto più alta di quanto il sistema meriti.

Considera il sistema più ingenuo possibile: per ogni parola cerca il mestiere
che quella parola svolge più spesso nei testi già etichettati, e scrive sempre
quello, senza mai guardare il contesto. Un sistema così, che non ha capito
nulla, sull'inglese dei giornali indovina già 92 parole su cento, perché
moltissime parole sono facili: «the» è sempre un articolo, «quickly» quasi
sempre un avverbio (come da noi «il» e «velocemente»). Le parole ambigue sono
poche nel vocabolario, ma sono fra quelle che si usano di più, e in un testo
inglese di giornale coprono più della metà delle parole scritte; anche queste,
però, il più delle volte svolgono lo stesso mestiere.

I sistemi migliori superano il 97, e il loro numero va letto sapendo da dove si
parte: [fra il 92 e il 97 c'è tutto il lavoro]{.pt-matita}, e ci sono tutte le
parole ambigue, cioè le uniche su cui ci sia davvero da discutere.

Per le entità lo stesso voto diventa una trappola. Prendi un testo di
100 parole che contiene una sola entità, «Enrico Fermi». Un sistema pigro che
non evidenzia *niente* indovina 98 parole su 100, il 98%, senza aver
trovato nulla. Un sistema che evidenzia soltanto «Enrico», lasciando fuori
«Fermi», ha prodotto un'entità sbagliata, perché mezza persona non
serve a nessuno.

Per questo il NER si giudica a evidenziature intere (conta soltanto il
segmento completo, del colore giusto) e con due domande. Di quello che hai
evidenziato, quanto era giusto? Di quello che andava evidenziato, quanto ne
hai trovato? Sono la precisione e il richiamo della {doc}`sezione sulle
metriche </MachineLearning/metriche>`, usati anche nella {doc}`sezione sulla
classificazione <classificazione-testo>`, dove comparivano con i loro nomi
inglesi, *precision* e *recall*.

Il voto unico $F_1$ riunisce le due risposte con la media armonica, una media
in cui un voto basso non viene nascosto da uno alto: si moltiplicano i due
voti, si raddoppia il prodotto e lo si divide per la somma dei due voti.

Supponi ora che un testo contenga dieci entità, e che un sistema ne evidenzi
una sola, quella giusta. Il primo voto è $1{,}0$, perché tutto quello che il
sistema ha segnalato era giusto. Il secondo voto è $0{,}1$, perché delle dieci
entità ne ha trovata una. La media che si fa a scuola gli darebbe un onorevole
$0{,}55$. Con la media armonica il prodotto è $0{,}10$, raddoppiato diventa
$0{,}20$, e diviso per la somma $1{,}1$ dà $0{,}18$: un voto molto più basso,
ed è quello che il sistema merita, perché ha trovato una sola entità su dieci.

`````

`````{tab} Superiore

Per il POS tagging la metrica è l’**accuratezza per token**,
$\text{acc} = \frac{\#\{i : \hat{t}_i = t_i\}}{n}$, che va letta rispetto a
una base di confronto onesta. La baseline che «assegna a ogni parola la sua
etichetta più frequente nel corpus» arriva già al 92% sull'inglese
giornalistico (con il tagset Penn, sul *Wall Street Journal*). [Lo spazio
reale di miglioramento sta quindi tutto nelle occorrenze ambigue]{.pt-matita},
le più difficili: è lì che si concentra il passaggio dal 92% al 97%, valore
che HMM, CRF e BERT raggiungono tutti sui treebank inglesi.

Per il NER si usano precisione, richiamo ed $F_1$ a livello di entità, con il
criterio dell’*exact match* reso standard dalle campagne di valutazione CoNLL
dei primi anni Duemila: un'entità predetta conta come corretta solo se
coincidono sia i confini del segmento sia il tipo. Siano $C$ l'insieme delle
entità corrette, $\hat{E}$ quello delle entità predette ed $E$ quello delle
entità di riferimento:

$$
\text{precisione} = \frac{|C|}{|\hat{E}|},
\qquad
\text{richiamo} = \frac{|C|}{|E|},
$$

dove la precisione misura quanto ci si può fidare di ciò che il sistema
estrae, e il richiamo quanta parte delle entità di riferimento il sistema
trova. La misura riassuntiva è la loro media armonica,

$$
F_1 = 2\cdot\frac{\text{precisione}\cdot\text{richiamo}}
{\text{precisione}+\text{richiamo}} .
$$

La severità dell'exact match si giustifica con l'uso a valle: un'entità con i
confini sbagliati inquina qualunque base di conoscenza la riceva. Il criterio
comporta però una penalizzazione asimmetrica. Un'entità con un confine
sbagliato conta due volte, come falso positivo (il segmento predetto) e come
falso negativo (il segmento corretto mancato), mentre non predire niente
produce un solo falso negativo; ne segue che un sistema che tace sui casi
dubbi può ottenere una $F_1$ più alta.

I conteggi si sommano su tutti i tipi di entità prima di calcolare precisione
e richiamo (media *micro*), e lo script di CoNLL, come la libreria `seqeval`
che lo riproduce, interpreta una `I-X` che segue una `O` come l'inizio di
un'entità. L'accuratezza per token, dominata dall'etichetta `O`, qui non
distingue i sistemi buoni da quelli cattivi: un sistema che predice sempre `O`
otterrebbe un punteggio altissimo pur essendo del tutto inutile.

`````

Davanti a «La vecchia porta la sbarra» un tagger sceglie la lettura che i dati
su cui è stato addestrato rendono più probabile: quasi certamente quella della
signora con la sbarra, perché le statistiche della lingua la favoriscono.
Assegnare un ruolo a ogni parola, però, è soltanto il primo passo: il modo in
cui le parole si legano fra loro per formare la frase è il tema
dell’{doc}`analisi sintattica <struttura-frase>`.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Il POS tagging assegna a ogni parola il suo mestiere nella frase (nome,
  verbo, articolo), scelto da una lista comune a tutte le lingue, i 17
  mestieri di Universal Dependencies. Le parole con due mestieri («porta»,
  «ancora») sono una minoranza del vocabolario, ma ricorrono di continuo nei
  testi, e a decidere quale mestiere stiano svolgendo è sempre il contesto.
- Il NER cerca persone, luoghi, organizzazioni e date. Lo schema BIO è il modo
  di dettare al telefono dove passare l'evidenziatore, con tre soli segnali per
  parola (qui comincio, qui continuo, qui la penna è sollevata), e grazie a
  questi segnali due persone di fila restano due persone e non diventano una
  sola. Un'evidenziatura dentro un'altra, però, non si può dettare.
- L'HMM è la recita dietro la tenda: le parole sono le battute che senti, le
  categorie grammaticali sono gli attori che non vedi. Gli attori si danno il
  cambio in scena secondo abitudini fisse, e ognuno ha il proprio copione di
  parole tipiche. I due libretti di abitudini si imparano contando su frasi già
  etichettate a mano. Lo stesso modello, con i suoni al posto delle categorie,
  è stato alla base del riconoscimento vocale per trent'anni.
- Viterbi è il navigatore che a ogni incrocio, per ogni corsia, conserva
  soltanto il modo migliore di arrivarci e scarta gli altri. Invece di provare
  tutti i percorsi, che sono quei quattro milioni di miliardi di miliardi,
  visita poche centinaia di corsie, e trova comunque, con certezza, il percorso
  migliore in assoluto.
- Alla recita dietro la tenda si sono poi affiancati i CRF, che non descrivono
  come parole ed etichette nascono insieme: vengono addestrati soltanto a
  scegliere l'etichetta giusta, e possono sfruttare indizi che alla recita
  sfuggono (la maiuscola iniziale, la fine della parola, un trattino).
  Assegnano il punteggio al percorso intero, e non incrocio per incrocio come
  il modello intermedio che li aveva preceduti. Per trovare il percorso
  migliore, però, ricorrono ancora al navigatore.
- Il tagger neurale legge la frase nei due sensi e produce un'etichetta per
  ogni parola, non una per l'intera frase; leggere anche all'indietro è lecito
  perché il testo è già disponibile per intero. ELMo gli fornisce in più, per
  ogni parola, un vettore che cambia con la frase, preso da due lettori
  addestrati su testo senza etichette a indovinare la parola successiva e
  quella precedente. Oggi il NER migliore si ottiene rifinendo un modello già
  addestrato (BERT).
- Per dare il voto alle parti del discorso si contano le parole etichettate
  correttamente, ma il numero va letto sapendo da dove si parte. Un sistema che
  assegna a ogni parola la sua etichetta più frequente, senza guardare il
  contesto, indovina già 92 parole su cento; i sistemi migliori superano il 97,
  e in quei cinque punti sta tutto il lavoro. Per le entità si giudica a
  evidenziature intere, confini e colore compresi, perché mezza persona non
  serve a nessuno.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il POS tagging assegna a ogni parola la sua categoria grammaticale: lo
  standard è il tagset universale a 17 categorie di Universal Dependencies. Le
  parole ambigue («porta», «ancora») sono poche nel vocabolario ma
  frequentissime nei testi, e a disambiguarle è il contesto.
- Il NER trova persone, luoghi, organizzazioni e date; lo schema BIO (`B-X`,
  `I-X`, `O`) lo riduce a un'etichettatura per token e tiene distinte le entità
  adiacenti, purché siano piatte e non sovrapposte. La variante IOB2 mette la
  `B` su ogni entità, la variante IOB1, usata nei dati originali del
  CoNLL-2003, solo fra due entità contigue dello stesso tipo.
- L'HMM è un modello generativo con stati nascosti (le etichette) e
  osservazioni (le parole):
  $P(t,w) = \prod_i P(t_i \mid t_{i-1}) P(w_i \mid t_i)$; transizioni ed
  emissioni si stimano come frequenze relative su un corpus annotato, con un
  modello a parte per le parole sconosciute. Lo stesso modello, con i suoni al
  posto delle etichette, è alla base del riconoscimento vocale classico.
- L'algoritmo di Viterbi trova la sequenza di stati ottima con la
  programmazione dinamica sul traliccio, con costo $O(n\,T^2)$ invece di
  $O(T^n)$, perché in ogni casella tiene soltanto il miglior cammino in arrivo.
  I CRF sono la variante discriminativa, e la loro normalizzazione globale
  evita il *label bias* dei MEMM.
- Il tagger neurale è una BiLSTM con uno strato lineare finale e
  cross-entropia per token: la bidirezionalità è legittima perché il testo è
  tutto disponibile. ELMo vi aggiunge rappresentazioni contestuali prese da un
  modello di linguaggio bidirezionale congelato e combinate strato per strato
  ($\gamma \sum_j s_j \mathbf{h}_{k,j}$), secondo l'approccio *feature-based*.
  Oggi i risultati migliori nel NER si ottengono con il fine-tuning di BERT.
- Per valutare il POS tagging si usa l'accuratezza per token (con una baseline
  già al 92% sull'inglese, tagset Penn), per il NER la F1 a livello di entità
  con exact match, perché mezza entità è un'entità sbagliata.
```
`````
