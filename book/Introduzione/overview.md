---
titolo_ricerca: "Intelligenza artificiale: dalle origini a oggi"
descrizione: "Che cos'è l'intelligenza artificiale, da ELIZA a oggi: che cosa
  sono un algoritmo e le regole imparate dai dati, e perché il campo è esploso
  adesso."
---
# Introduzione

```{image} ../figures/aperture/introduzione.png
:class: pt-apertura only-light
:width: 100%
:alt: Un cilindro da prestigiatore da cui, al posto del coniglio, escono degli ingranaggi.
```

```{image} ../figures/aperture/introduzione-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un cilindro da prestigiatore da cui, al posto del coniglio, escono degli ingranaggi.
```

Joseph Weizenbaum era un informatico tedesco emigrato negli Stati Uniti e
professore al MIT. Nel 1966 presentò ELIZA, il capostipite dei *chatbot*: un
programma con cui si poteva conversare per iscritto, digitando una frase e
leggendo la risposta. L'articolo in cui lo descrive si apre con questa frase
{cite}`weizenbaum1966eliza`:

>Si dice che spiegare sia dissolvere l'incanto.[^spiegare-via]

[^spiegare-via]: «It is said that to explain is to explain away»,
    nell'originale. *To explain away* è un verbo frasale che l'italiano non
    ha: vuol dire spiegare una cosa fino a toglierle ogni mistero, e con
    quello ogni importanza. In italiano quel verbo pretende un oggetto che
    l'inglese sottintende, e l'oggetto viene dallo stesso paragrafo
    dell'articolo, dove Weizenbaum scrive che appena il programma è
    smascherato «its magic crumbles away».

Weizenbaum osservava che nei programmi che sembrano intelligenti questa massima
si avvera alla perfezione: finché il meccanismo resta nascosto la macchina
appare prodigiosa, ma appena qualcuno lo spiega l'incanto si sgretola. Il
meccanismo di ELIZA si spiega in poche righe.

Il programma vero e proprio, da solo, non recitava nessuna parte: era un motore
che riconosceva degli schemi, cioè frammenti di frase dalla forma fissa, come
«mi sento ___» o «mia madre ___». La parte da recitare dipendeva da un
*copione*: un foglio di regole scritto a parte, che si poteva cambiare senza
modificare il programma.

Il copione più celebre si chiamava DOCTOR. Con questo copione il programma
conversava come uno psicoterapeuta: riconosceva nella frase dell'utente uno
schema noto e gliela restituiva riformulata. Ad esempio, «Mi sento infelice»
diventava «pensa che venire qui la aiuterà a non sentirsi infelice?», e alla
parola «madre» il programma rispondeva «mi parli della sua famiglia».

Il programma non capiva niente, e la sua memoria si riduceva a una manciata di
frasi dette in precedenza dall'utente: le conservava e le riprendeva quando
nella frase nuova non riconosceva nessuno schema.

Con ELIZA Weizenbaum voleva mostrare quanto fosse superficiale la comunicazione
fra uomo e macchina, e ottenne il contrario. Rimase sgomento davanti al numero
di persone che attribuivano al suo programma sentimenti umani. Perfino la sua
segretaria, che lo aveva visto lavorarci per mesi e sapeva benissimo che era
soltanto un programma, gli chiese di uscire dalla stanza per poter conversare
con ELIZA in privato {cite}`weizenbaum1976computer`.

Il suo programma era soltanto una lista di istruzioni, o conteneva qualcosa di
più? E se era un semplice programma, perché attribuirgli una parola così ricca
di significato come l’*intelligenza*?

Queste domande rimandano a una domanda più generale: che cos'è l'intelligenza
artificiale? In inglese si dice *Artificial Intelligence*, e la sigla **AI** si
incontra dappertutto. Ogni anno l'intelligenza artificiale si perfeziona, e
ogni anno sembra sfuggire un po’ di più a una definizione precisa.

Per ELIZA la risposta alla prima domanda è breve e deludente: era soltanto una
lista di istruzioni. Per altri programmi questa risposta non basta, e dire che
cosa sia l'intelligenza artificiale richiede più spazio. Bisogna prima vedere
che cosa distingue un programma scritto riga per riga da un programma che
ricava le proprie regole dagli esempi.

In ELIZA la separazione fra il motore e il foglio delle regole è già un passo
in quella direzione. Le regole, infatti, sono un testo che il programma legge,
e un testo si può produrre anche senza scriverlo a mano. Nel 1966, però, ogni
regola era ancora scritta da una persona, una per una.
[L'apprendimento automatico comincia quando nessuno scrive più quel foglio e
le regole si ricavano dagli esempi]{.pt-matita}.

In questo capitolo ripercorriamo le origini dell'intelligenza artificiale, dai
sillogismi di Aristotele al seminario di Dartmouth e ai due inverni della
disciplina. Definiamo poi che cos'è un algoritmo, partendo da quello di
Euclide, e vediamo perché per molti compiti le regole si ricavano dagli esempi
invece di essere scritte a mano. Riprendiamo quindi la funzione obiettivo,
cioè il punteggio che l'addestramento fa salire, e spieghiamo perché i
risultati di oggi sono arrivati così tardi. Seguono il primo programma in
Python, i limiti di ciò che una macchina può calcolare e l'intelligenza
artificiale nei robot.

## Le origini dell'intelligenza artificiale

L'idea di costruire qualcosa che ci somigli è antica quanto il pensiero. La
scienza che tenta di realizzarla, invece, è giovane: nasce nel decennio
successivo alla seconda guerra mondiale, quando per la prima volta esistono
macchine su cui metterla alla prova.

Nella vita di tutti i giorni l'intelligenza artificiale è entrata due volte.
Negli anni Dieci (il decennio 2010–2019) è entrata senza farsi notare: stava
dentro il traduttore automatico, nei suggerimenti di un negozio online, nel
riconoscimento dei volti nelle fotografie. La usavano tutti, ma quasi nessuno
la chiamava per nome. Dal novembre 2022, con ChatGPT, è diventata invece
qualcosa con cui si conversa di proposito, e in pochi mesi il suo nome era noto
a chiunque.

Il salto che il pubblico ha percepito alla fine del 2022 era cominciato, in
realtà, cinque anni prima, con un articolo del 2017 intitolato *Attention Is
All You Need*, «l'attenzione è tutto ciò che serve»
{cite}`vaswani2017attention`. Da quell'articolo è nata la famiglia di programmi
con cui oggi si conversa, descritta nel {doc}`capitolo sui Transformer
</Transformers/overview>`.

Nel 2022 si aggiunsero due novità: l'ultima fase dell'addestramento, condotta
con istruzioni e giudizi forniti da persone {cite}`ouyang2022training`, e un
luogo diverso in cui incontrare questa tecnologia. Prima era nascosta dentro
servizi che facevano altro (traduci questa pagina, suggerisci un film), e
nessuno le rivolgeva la parola; dal 2022 le si scrive direttamente, in una
finestra di conversazione.

Le domande da cui nasce l'AI, però, sono più antiche dei calcolatori: filosofi
e matematici se le sono poste per duemila anni, come ricostruiscono Russell e
Norvig nel loro manuale {cite}`russell2020artificial`.

Il primo che ci ha lasciato per iscritto un sistema delle regole del
ragionamento corretto è Aristotele, nel IV secolo a.C. Il suo sistema si basa
sui **sillogismi**, cioè su catene di tre frasi in cui la terza discende dalle
prime due per la sola forma in cui sono scritte.

L'esempio più noto (probabilmente di Sesto Empirico, non di Aristotele) è
«tutti gli uomini sono mortali; Socrate è un uomo; quindi Socrate è mortale».
Si noti che per trarre la conclusione non serve sapere chi fosse Socrate: basta
la struttura delle prime due frasi. In questo senso le conclusioni si ottengono
«meccanicamente», e il sillogismo è il più antico tentativo giunto fino a noi
di scrivere le regole del pensiero come si scriverebbero quelle di un gioco.

Dopo Aristotele bisogna aspettare quasi due millenni, fino al Seicento, quando
compaiono le prime macchine capaci di eseguire calcoli. Hobbes ipotizzò che
ragionare fosse una specie di calcolo, come se nella nostra testa eseguissimo
addizioni e sottrazioni. Pascal costruì una di quelle macchine, la
Pascalina.[^schickard] Annotò che la macchina aritmetica produce effetti che
sembrano più vicini al pensiero di tutto ciò che fanno gli animali, ma non fa
niente che permetta di attribuirle una volontà, che gli animali invece hanno.

Cartesio, infine, tracciò una distinzione netta fra mente e materia: sosteneva
che il pensiero è fatto di una sostanza diversa da quella del corpo e non
obbedisce alle stesse leggi. Una macchina, invece, è materia e nient'altro: se
Cartesio avesse ragione, nessuna macchina potrebbe mai avere una mente.

[^schickard]: Non è la prima di cui si abbia notizia. Wilhelm Schickard ne
    descrisse una a Keplero nel 1623 e di nuovo l'anno dopo, in due lettere che
    sono quasi tutto quello che ce ne resta: la macchina andò distrutta in un
    incendio e la sua esistenza si riscoprì solo tre secoli dopo.

I filosofi hanno posto quasi tutte le domande dell'AI, ma per passare a una
scienza vera e propria serviva qualcosa che la filosofia non forniva. Una
macchina, infatti, opera su numeri e simboli, non su significati: per affidarle
un'idea bisogna prima ridurre quell'idea a un calcolo. Aristotele aveva scritto
quali passaggi del ragionamento fossero leciti, ma non come farli eseguire a
una macchina.

Servivano strumenti che a metà del Novecento la matematica possedeva già
{cite}`russell2020artificial`. In particolare, la logica era diventata un
calcolo, con simboli e regole come quelli dell'algebra (Boole nel 1847, Frege
nel 1879). La probabilità permetteva di ragionare anche quando l'informazione è
incerta. Una branca nuova, la teoria del calcolo, stabiliva poi che cosa un
procedimento meccanico può calcolare e che cosa no. Questa teoria ha una
{doc}`sezione tutta sua <calcolabile>`, perché quei limiti riguardano anche i
programmi che imparano.

Accanto a questi strumenti c'erano le discipline nate per guidare le decisioni.
La **ricerca operativa** studia come scegliere il piano migliore quando le
risorse sono scarse, ad esempio quali camion mandare su quali strade. La
**teoria del controllo** studia come tenere un sistema sulla rotta voluta
correggendolo di continuo, ed è la matematica del termostato e del pilota
automatico. La **teoria dei giochi** studia come decidere quando dall'altra
parte c'è qualcuno che decide a sua volta.

Viste da vicino, queste discipline procedevano in fondo allo stesso modo.
Ognuna definiva un punteggio che misura il risultato delle decisioni prese:
quanto costa il percorso dei camion, di quanto la temperatura si scosta da
quella voluta, quanto si guadagna in una partita. Il costo e lo scarto si
vogliono piccoli e il guadagno grande, ma il principio è lo stesso: si cercano
le decisioni che spostano il punteggio nel verso desiderato. Questo punteggio
prende il nome di **funzione obiettivo**.

Russell e Norvig chiamano questo schema il **modello standard** dell'AI: si
costruiscono sistemi che agiscono «nel modo migliore possibile», e a stabilire
quale sia il modo migliore è la funzione obiettivo che si fornisce al sistema
{cite}`russell2020artificial`.

L'AI e la teoria del controllo restano comunque due campi distinti, perché l'AI
nacque in parte per superare i limiti della teoria del controllo
{cite}`russell2020artificial`. La matematica del controllo sapeva tenere in
rotta un sistema descritto da pochi numeri che cambiano nel tempo (la velocità,
la temperatura, l'angolo del timone), ma non andava oltre. Capire una frase,
riconoscere che cosa c'è in una fotografia, decidere in quale ordine compiere
le azioni che portano a un obiettivo: questi problemi erano del tutto estranei
al suo campo d'azione.

Nel 1950 Alan Turing propose di sostituire la domanda «le macchine possono
pensare?» con un esperimento concreto, il *gioco dell'imitazione*, oggi noto
come **test di Turing**. Se conversando a distanza non riesci a capire se
dall'altra parte c'è una persona o un programma, la domanda di partenza si può
mettere da parte {cite}`turing1950computing`.[^gioco-imitazione]

[^gioco-imitazione]: Nella forma in cui Turing lo introduce il gioco non
    riguarda affatto le macchine: i giocatori sono tre, un uomo, una donna e un
    interrogante che deve indovinare chi dei due sia l'uomo. La macchina entra
    subito dopo, e la domanda diventa: che succede se a fare
    quella parte è un calcolatore? La versione «umano contro programma» che
    tutti chiamano test di Turing è la lettura moderna, non l'esperimento
    originale.

Il gioco misura soltanto se la conversazione è credibile, e non dice se
dall'altra parte qualcuno abbia capito. ELIZA, ad esempio, non comprendeva
nulla, eppure riusciva a far credere il contrario a chi conversava con lei.
Oggi questo fenomeno si chiama **effetto ELIZA**, e ne riparla
{doc}`Dialogo e chatbot </NaturalLanguageProcessing/dialogo-chatbot>`.

Il termine *intelligenza artificiale* compare per la prima volta nel 1955,
nella proposta con cui John McCarthy, Marvin Minsky, Nathaniel Rochester e
Claude Shannon chiedevano i fondi per un seminario estivo al Dartmouth College.
Quel seminario, tenuto nell'estate del 1956, è ricordato come l'atto di nascita
ufficiale della disciplina. La proposta partiva da una congettura: ogni aspetto
dell'apprendimento, o di qualunque altra caratteristica dell'intelligenza, si
può in linea di principio descrivere con tanta precisione da poterlo far
simulare a una macchina {cite}`russell2020artificial`.

Il compito del nuovo campo era rendere automatiche attività che fino ad allora
soltanto una persona sapeva svolgere: usare il linguaggio, riconoscere
immagini, giocare a scacchi, dimostrare teoremi, guidare un'automobile.
L'intelligenza artificiale riguarda quindi, almeno in potenza, ogni attività
della mente, eppure è una delle scienze più giovani. Quando l'AI nasce,
infatti, la fisica moderna ha quasi tre secoli di storia, a partire dai
*Principia* di Newton (1687), mentre i calcolatori elettronici esistono da una
decina d'anni.

Fra il seminario di Dartmouth e i risultati che oggi diamo per scontati, però,
il progresso non è stato continuo. La disciplina ha attraversato due lunghi
**inverni** (*AI winters*), periodi in cui le promesse non mantenute portarono
al taglio dei finanziamenti.

Il primo inverno arriva negli anni Settanta. Le promesse del decennio
precedente (una macchina che traduce, che dimostra teoremi, che vede) non erano
state mantenute nei tempi previsti. Nel 1973 un rapporto commissionato al
matematico James Lighthill dallo Science Research Council britannico stroncò il
campo, e di conseguenza il governo britannico decise di togliere i fondi alla
ricerca sull'AI in tutte le università tranne due
{cite}`russell2020artificial`.

Il secondo inverno arriva alla fine degli anni Ottanta, quando entra in crisi
il mercato dei **sistemi esperti**, cioè di programmi che racchiudevano in
migliaia di regole scritte a mano le conoscenze di uno specialista. All'interno
del loro campo ristretto i sistemi esperti funzionavano; appena fuori
fallivano, perché ogni caso non previsto richiedeva una regola nuova. Chi ci
lavorava chiamava questo problema il collo di bottiglia
dell'acquisizione della conoscenza: le conoscenze esistevano, nella testa degli
specialisti, ma tradurle in regole e tenere aggiornate le regole costava più di
quanto rendesse.

A questo secondo inverno è seguito il modo di lavorare opposto, che consiste
nel ricavare le regole dagli esempi invece di scriverle a mano. Oltre ai due
inverni che hanno riguardato tutto il campo, le reti neurali ne hanno
attraversato uno tutto loro, raccontato per esteso nel
{doc}`capitolo che porta il loro nome
</RetiNeurali/overview>`.

Quell'inverno comincia nel 1969, con *Perceptrons* di Minsky e Papert, che
dimostrava i limiti del percettrone, la versione più semplice di quelle reti
{cite}`minsky1969perceptrons`. Si intreccia poi con l'inverno degli anni
Settanta, perché i tagli seguiti al rapporto Lighthill colpirono tutto il
campo.

L'inverno delle reti neurali finisce nel 1986, quando un articolo pubblicato su
*Nature* da David Rumelhart, Geoffrey Hinton e Ronald Williams mostra come
addestrare una rete a più strati. Il metodo si chiama **retropropagazione
dell'errore** (*backpropagation*): per ciascuno dei numeri regolabili della
rete calcola di quanto cambierebbe l'errore se quel numero venisse modificato
di poco, e quindi in quale verso conviene correggerlo. Paul Werbos lo aveva
formulato dodici anni prima, nella sua tesi di dottorato
{cite}`rumelhart1986learning,werbos1974beyond`.

Nel frattempo i programmi basati su regole scritte a mano ottenevano risultati
notevoli, e non solo in laboratorio. Una delle auto che negli anni Novanta si
guidavano da sole circolava sulle strade italiane, ed era una Lancia Thema. Si
chiamava ARGO, e fu costruita a partire dal 1996 all'Università di Parma da un
gruppo di ricercatori e ingegneri guidato da Alberto Broggi.

L'auto vedeva la strada con due telecamere in bianco e nero montate in coppia,
come i nostri due occhi. Le decisioni spettavano a un computer di bordo del
tutto ordinario per l'epoca: un Pentium 200 MMX, un processore
incomparabilmente più lento di quello del telefono che oggi tieni in tasca.
ARGO sapeva sterzare da sola, restare al centro della corsia e accorgersi degli
ostacoli davanti a sé. Nel giugno 1998, nella prova «MilleMiglia in
Automatico», percorse circa 2.000 km sulle autostrade italiane, e per circa il
94% del tragitto fu il programma a governare lo sterzo; l'acceleratore e il
freno restavano affidati al guidatore.

ARGO non fu la prima: negli stessi anni la VaMP di Ernst Dickmanns viaggiava
sulle autostrade europee, e la Navlab 5 della Carnegie Mellon University, in
Pennsylvania, attraversava gli Stati Uniti. Di ARGO colpisce l'economia
dei mezzi: mentre la VaMP trasportava armadi di elettronica costruita apposta,
ARGO lavorava con due telecamere in bianco e nero e un personal computer di
quelli che si compravano in negozio.

In ARGO, però, non c'era niente che avesse imparato qualcosa. Le regole per
riconoscere la corsia e gli ostacoli erano state scritte a mano, una alla
volta, da qualcuno che sapeva già che aspetto ha una striscia bianca su un
asfalto grigio.

Nel 2010 il gruppo di Broggi è riuscito a far viaggiare dall'Italia alla Cina
dei furgoni elettrici che si guidavano da soli. La sfida, chiamata VIAC (VisLab
Intercontinental Autonomous Challenge), prevedeva un percorso di più di
tredicimila chilometri da Parma a Shanghai. I furgoni erano quattro e
viaggiavano a coppie: due erano in marcia mentre gli altri due si ricaricavano.

In ogni coppia i furgoni procedevano in fila. Quello di testa apriva la strada,
e ogni tanto una persona interveniva per scegliere il percorso o per risolvere
le situazioni che il sistema non sapeva gestire; quello dietro seguiva il primo
in completa autonomia. Non furono quindi tredicimila chilometri senza nessuno
al volante: i furgoni che seguivano ne percorsero in tutto circa 8.300 in
modalità autonoma. Nel 2010 era comunque un risultato senza precedenti.

## Che cos'è un algoritmo

Un **algoritmo** è una ricetta, cioè una lista finita di istruzioni precise:
non lasciano dubbi su che cosa fare e, eseguite nell'ordine giusto, portano a
un risultato in un numero finito di passi. La parola deriva dal nome di
al-Khwarizmi, un matematico persiano del IX secolo, ma gli algoritmi sono più
antichi della parola.

Si ritiene che il primo algoritmo non banale sia quello di Euclide
{cite}`russell2020artificial`, che oltre due millenni fa trovò il modo di
calcolare il massimo comune divisore di due numeri. Applicato a $12$ e $8$, per
esempio, l'algoritmo restituisce $4$. Il {doc}`primo programma
<massimo_comune_divisore>` lo scrive in Python, dopo averne studiato il
funzionamento.

`````{tab} Elementare
Il **massimo comune divisore** (MCD) di $12$ e $8$ è il numero più grande che
li divide entrambi senza resto. Puoi immaginarlo così: hai un pavimento
rettangolare di $12 \times 8$ mattonelle e vuoi ricoprirlo con piastrelle
quadrate, tutte uguali, senza tagliarne nessuna. La piastrella più grande con
cui ci riesci è quella da $4 \times 4$.

Il procedimento di Euclide per trovare il MCD è elegante: dividi il numero più
grande per il più piccolo e guarda il resto. Ad esempio, $12$ diviso $8$ dà
resto $4$. Ora ripeti la divisione con il numero per cui hai appena diviso e
con il resto: $8$ diviso $4$ dà resto $0$. Appena compare il resto zero, il MCD
è il numero per cui hai appena diviso, cioè il divisore dell'ultima divisione
(qui $4$). Non hai dovuto elencare i divisori né procedere per tentativi: sono
bastate due divisioni. Se poi il resto è zero già alla prima divisione, vale la
stessa regola e hai soltanto finito prima: $12$ diviso $6$ dà resto $0$, e il
MCD è $6$.

Perché il procedimento funziona si vede sul pavimento. Dal rettangolo di
$12 \times 8$ ritaglia il quadrato più grande che ci sta, $8 \times 8$: avanza
una striscia di $8 \times 4$, e la larghezza della striscia è proprio il resto
della divisione. Una piastrella che copre senza tagli il pavimento intero copre
senza tagli anche il quadrato ritagliato, e quindi anche la striscia che
avanza; allo stesso modo, una piastrella che copre senza tagli la striscia
copre anche il pavimento intero. Perciò [cercare la piastrella più grande per
$12$ e $8$, o cercarla per $8$ e $4$, è lo stesso problema, solo più
piccolo]{.pt-matita}.

Dalla striscia ritaglia poi due quadrati di $4 \times 4$: questa volta non
avanza niente, e quando non avanza niente l'ultimo quadrato ritagliato è la
piastrella cercata.

Il vantaggio di questo procedimento è che le divisioni restano poche anche
quando i numeri crescono. Per due numeri lunghi cento cifre ne bastano al
massimo cinquecento, cinque per cifra. Se invece provassi i divisori uno per
uno, cioè tutti i numeri fino al più piccolo dei due, dovresti fare un numero
di divisioni che può arrivare a un $1$ seguito da cento zeri. È un numero
enorme: gli atomi dell'intero universo osservabile si stimano intorno a un $1$
seguito da ottanta zeri, un numero cento miliardi di miliardi di volte più
piccolo.

Che le divisioni siano poche, però, non vuol dire che il calcolo duri poco. Il
numero delle divisioni cresce con la *lunghezza* dei numeri: al più cinque per
ogni cifra in più, e in media meno di due. Ciascuna divisione, inoltre, su
numeri da cento cifre richiede molto più lavoro che su numeri da una cifra.
`````

`````{tab} Superiore
Consideriamo due interi $a \ge 0$ e $b > 0$. L'algoritmo si basa sull'identità
$\mathrm{MCD}(a, b) = \mathrm{MCD}(b,\, a \bmod b)$, dove $a \bmod b$ è il
resto della divisione intera, $0 \le a \bmod b < b$. Il caso base è
$\mathrm{MCD}(a, 0) = a$ per $a > 0$, mentre $\mathrm{MCD}(0, 0)$ si pone
uguale a $0$ per convenzione. Il ciclo termina, poiché a ogni passo il secondo
argomento decresce strettamente e resta non negativo.

La correttezza segue dal fatto che ogni divisore comune di $a$ e $b$ divide
anche $a \bmod b = a - \lfloor a/b \rfloor\, b$ e che, viceversa, ogni divisore
comune di $b$ e $a \bmod b$ divide
$a = \lfloor a/b \rfloor\, b + (a \bmod b)$. Ne segue che [i due insiemi di
divisori comuni coincidono, e quindi il massimo è invariante a ogni
passo]{.pt-matita}. Ad esempio, per $a=12$ e $b=8$ la successione delle coppie
è $(12, 8) \to (8, 4) \to (4, 0) \Rightarrow 4$.

Il numero di passi $N$ è $O(\log \min(a, b))$. Più precisamente, se
$a > b \ge 1$ vale $b \ge F_{N+1} \ge \varphi^{N-1}$, dove $F_k$ sono i numeri
di Fibonacci e $\varphi = (1+\sqrt{5})/2$ (teorema di Lamé, 1844). Ne segue
$N \le 1 + \log_\varphi b$, cioè, poiché $N$ è intero, al più cinque passi per
cifra decimale di $b$. Il caso peggiore è quello di due numeri di Fibonacci
consecutivi, con $\log_\varphi 10 \approx 4{,}78$ passi per cifra. In media i
passi sono circa $\tfrac{12\ln 2}{\pi^2}\ln b$, poco meno di due per cifra
{cite}`knuth1997seminumerical`.

Per questa efficienza, e non solo per la sua antichità, l'idea di Euclide è
ancora oggi presente nelle librerie standard di quasi tutti i linguaggi
(`math.gcd` in Python, `std::gcd` in C++ dal 2017; la libreria standard del C
non ha una funzione equivalente).

Osserviamo che la stima riguarda il numero dei *passi*, e che il logaritmo è
calcolato sul *valore* di $\min(a, b)$: per due numeri di $n$ cifre, quindi, i
passi sono $O(n)$, non $O(\log n)$. Inoltre, con interi lunghi ogni passo
richiede una divisione, il cui costo è proporzionale al numero di cifre del
quoziente moltiplicato per quello del divisore. Il numero totale di cifre dei
quozienti resta però $O(n)$, perché il prodotto dei quozienti non supera il
numero di partenza. Il tempo totale è quindi $O(n^2)$, e non l’$n^3$ che si
otterrebbe moltiplicando il numero dei passi per il costo massimo di una
divisione.

Le librerie non eseguono il ciclo in questa forma. CPython usa una
variante, l'algoritmo di Lehmer, che lavora sulle cifre più significative in
precisione singola ed evita molte divisioni su interi lunghi: la classe di
complessità resta $O(n^2)$, ma la costante è molto migliore. Per numeri enormi,
librerie come GMP ricorrono ad algoritmi subquadratici di tipo *half-GCD*
(Knuth, 1970; Schönhage, 1971), con costo $O(M(n)\log n)$, dove $M(n)$ è il
costo di una moltiplicazione fra numeri di $n$ cifre.
`````

La {numref}`fig-euclide-scende` mostra lo stesso procedimento applicato a
un'altra coppia di numeri, $60$ e $48$, la stessa su cui lavora il primo
programma.

```{figure} ../figures/euclide-scende.svg
:name: fig-euclide-scende
:alt: "L'algoritmo di Euclide applicato a 60 e 48. Ogni riga è una tappa, con tre scatole (dividendo, divisore, resto) e accanto la divisione per esteso: 60 = 1 × 48 + 12, poi 48 = 4 × 12 + 0. Due frecce per riga portano il divisore al posto del dividendo e il resto al posto del divisore, così la coppia (60, 48) diventa (48, 12) e poi (12, 0). Quando il divisore è zero il ciclo si ferma, e il 12 rimasto a sinistra è il massimo comune divisore."
:width: 92%

La discesa di Euclide su 60 e 48: a ogni passo il divisore prende il posto del
dividendo e il resto prende il posto del divisore, e così i numeri diventano
sempre più piccoli. Quando il divisore arriva a zero il procedimento si ferma,
e il numero rimasto a sinistra è il massimo comune divisore. In tutto bastano
due divisioni, senza provare nemmeno un candidato.
```

## Quando le regole non si scrivono

L'algoritmo di Euclide è una ricetta, e ogni ricetta ha un autore: qualcuno ha
capito come si risolve il problema e ne ha scritto i passi. Per duemila anni
tutti gli algoritmi sono nati così, e così nasce ancora la maggior parte dei
programmi che usi ogni giorno: chi li ha scritti sapeva già che cosa dovevano
fare, riga per riga.

Il limite delle ricette si vede bene con una fotografia. Per un computer una
fotografia è un rettangolo di puntini, detti **pixel**, e ogni pixel è una
terna di numeri, che indicano quanto rosso, quanto verde e quanto blu ci sono
in quel punto. Una fotografia scattata con un telefono contiene qualche milione
di pixel.

Prova ora a scrivere la ricetta per riconoscere un gatto in una fotografia. La
ricetta non può parlare di orecchie a punta: deve dire che cosa fare con quei
milioni di numeri, e deve funzionare anche quando il gatto è di spalle, in
controluce o mezzo nascosto dietro una sedia. Nessuno è mai riuscito a
scriverne una che funzioni in tutti i casi, e non per pigrizia: non conosciamo
quella ricetta, anche se i nostri occhi e il nostro cervello la eseguono in un
decimo di secondo.

Dove la ricetta non si sa scrivere si segue un'altra strada. Invece di scrivere
le regole, si raccolgono gli **esempi** (migliaia di fotografie con scritto
accanto «gatto» oppure «non gatto») e si lascia che sia il programma a trovare
che cosa distingue le une dalle altre. In altri termini, [nessuno scrive le
regole: emergono dai dati]{.pt-matita}. È in questo senso che un programma
*impara*; per lo stesso motivo, quando si lavora così, i dati contano quanto il
codice.

Contro l’idea di un programma che impara esiste un’obiezione vecchia di quasi
due secoli, e una parte della sua storia si è svolta in Italia, a Torino. Nel
1840 il matematico inglese Charles Babbage vi presentò il progetto della sua
*macchina analitica*, un calcolatore fatto di ingranaggi. La macchina avrebbe
dovuto eseguire una dopo l’altra le istruzioni scritte su schede di cartone
perforate, un po’ come oggi un computer esegue un programma, ma non fu mai
costruita.

La descrisse, in un articolo in francese, Luigi Federico Menabrea, un ufficiale
del genio che insegnava all’Accademia militare di Torino e che quasi trent’anni
dopo sarebbe diventato capo del governo italiano. La matematica inglese Ada
Lovelace tradusse l’articolo e lo accompagnò con note lunghe più del doppio
dell’articolo stesso, in cui mostrava fra l’altro come istruire la macchina,
passo per passo, a eseguire un calcolo lungo. In una di quelle note scrisse che
la macchina «non pretende affatto di creare qualcosa da sé: può fare qualunque
cosa noi sappiamo ordinarle di eseguire» {cite}`menabrea1843sketch`.

Nello stesso articolo del 1950 in cui proponeva il suo test, Turing mise quella
frase fra le obiezioni alle macchine pensanti e la chiamò «obiezione di Lady
Lovelace» (Lady è il titolo nobiliare: è la stessa Ada Lovelace).

Qualche pagina più avanti Turing riprese l’argomento con una proposta che
esprime l’idea degli esempi con un’altra immagine. Invece di costruire una
mente adulta, con tutte le regole già scritte al suo interno, proponeva di
costruire la mente di un bambino e poi di educarla. La mente di un bambino,
scriveva, è «qualcosa come un quaderno appena comprato in cartoleria», con poco
meccanismo e molti fogli bianchi {cite}`turing1950computing`. Il quaderno
bianco corrisponde al programma prima che abbia visto le fotografie;
l’educazione corrisponde alle migliaia di fotografie con scritto accanto
«gatto» oppure «non gatto».

La fase in cui il programma esamina gli esempi e modifica sé stesso si chiama
**addestramento**. Il risultato dell'addestramento, cioè il programma già
modificato e pronto a rispondere su fotografie che non ha mai visto, si chiama
**modello**. La scritta «gatto» accanto a ciascuna fotografia si chiama
**etichetta**.

Le fotografie etichettate a mano, però, sono il caso più facile da raccontare,
non l'unico né il più diffuso. La risposta giusta può anche essere già
contenuta nel materiale di cui si dispone. In un testo, ad esempio, si nasconde
la parola successiva e si chiede al programma di indovinarla. Le etichette,
allora, sono tante quante le parole del testo e non costano niente, perché le
fornisce il testo stesso.

Si svolge così la prima fase dell'addestramento dei modelli di cui oggi si
parla di più. Quindi «imparare dagli esempi» non vuol dire per forza che
qualcuno abbia etichettato qualcosa.

Da questa idea derivano i tre nomi che si incontrano più spesso:

- il **machine learning** (apprendimento automatico) è l'idea di
  ricavare le regole dagli esempi invece di scriverle a mano;
- il **deep learning** (apprendimento profondo) è il machine learning fatto
  con le **reti neurali** (il nome viene dal cervello, che le ha ispirate alla
  lontana), cioè con programmi composti da molti passaggi elementari disposti
  in **strati** successivi. Ogni strato trasforma i numeri dello strato
  precedente in una descrizione un po’ più astratta: ad esempio, in una rete
  che esamina fotografie si passa dai pixel ai bordi, dai bordi alle forme,
  dalle forme al gatto. «Profondo» vuol dire soltanto che gli strati sono
  molti, uno sopra l'altro, e nessuno scrive a mano che cosa ciascuno strato
  debba cercare;
- il **reinforcement learning** (apprendimento per rinforzo) è il caso in cui
  gli esempi giusti non esistono e il programma impara dalle conseguenze delle
  proprie azioni: prova, riceve un punteggio, riprova. È il caso che
  incontreremo nella {doc}`sezione sulla robotica <applicazioni>`, con il
  robot che impara a camminare.

Lo schema più diffuso rappresenta l'intelligenza artificiale, il machine
learning e il deep learning come tre cerchi uno dentro l'altro. Per questi tre
lo schema è corretto: il deep learning è un modo di fare machine learning, e il
machine learning è un modo di fare intelligenza artificiale.

Il reinforcement learning è un altro tipo di machine learning, diverso
dall'imparare da esempi con la risposta scritta accanto, perché l'unico
giudizio che il programma riceve è un punteggio. Può usare le reti profonde (e
allora si parla di *deep reinforcement learning*) oppure farne a meno.
L'intelligenza artificiale, infine, è più ampia di tutto il machine learning:
comprende anche i programmi che ragionano su regole scritte a mano o che
cercano fra le mosse possibili. Questa è la sua parte classica, la stessa a cui
appartengono i sistemi esperti del secondo inverno.

Se ne ricava una definizione pratica, e provvisoria: l'intelligenza artificiale
si occupa dei compiti per cui nessuno sa scrivere a mano una ricetta che
funzioni nel mondo reale.

Questa definizione esclude la lavatrice. Anche una lavatrice decide da sola
quando fermare il risciacquo, ma per quella decisione la ricetta esiste, sta in
poche righe e funziona: un tecnico ha stabilito quale sensore leggere e oltre
quale soglia fermarsi. Per riconoscere un gatto, tradurre una frase o far
camminare un robot su un terreno qualunque, invece, la ricetta non esiste, e
bisogna farla emergere dai dati.

D'altra parte, la definizione include i sistemi esperti, che tentavano comunque
di scrivere quella ricetta a mano, una regola alla volta. Il loro fallimento è
una delle ragioni per cui oggi le regole si ricavano dagli esempi.

Possiamo ora tornare alla domanda su ELIZA. Quel programma non aveva niente di
più di una lista di istruzioni, e per questo il suo incanto si sgretola appena
lo si spiega. I programmi che imparano dagli esempi hanno qualcosa di più, ma è
meno misterioso e più scomodo di quanto si immagini. Nessuno ha scritto le
regole che questi programmi seguono e, nei modelli grandi, nessuno sa
elencarle tutte, nemmeno chi li ha costruiti.

Da questa caratteristica derivano sia i risultati sia i problemi. I metodi per
esaminare comunque l'interno di un modello sono il tema di
{doc}`Interpretabilità </Interpretabilita/overview>`; i danni che quei
programmi possono causare sono il tema di {doc}`AI responsabile
</AIResponsabile/overview>`.

## Il punteggio da far salire

Le regole emergono dai dati, ma qualcosa deve dire al programma se sta
migliorando o peggiorando. A dirlo è di nuovo la funzione obiettivo, la stessa
con cui la ricerca operativa valutava un piano e la teoria del controllo
misurava lo scarto dalla rotta. Questa volta, però, il punteggio si vuole alto,
e a cercare le decisioni che lo fanno salire non è un ingegnere ma
l'addestramento.

All'interno di un programma che impara c'è, quasi sempre, un elenco di numeri,
spesso lunghissimo, detti **parametri**. Tutti insieme si indicano con la
lettera greca $\theta$ (theta), e la funzione obiettivo, che dipende da essi,
si scrive $J(\theta)$. L'addestramento modifica soltanto $\theta$, e il
comportamento del programma cambia di conseguenza.

`````{tab} Elementare
A un robot aspirapolvere assegni un punteggio: $+1$ per ogni briciola raccolta,
$-1$ per ogni urto contro un mobile. Ad esempio, se in un giro del salotto
raccoglie $30$ briciole e urta $5$ volte contro un mobile, totalizza
$30 - 5 = 25$ punti. Questo modo di assegnare i punti è la sua funzione
obiettivo: non gli spieghi *come* pulire, gli dici soltanto *che punteggio*
vuoi veder salire.

Al suo interno il robot ha alcune manopole, che sono i suoi parametri: regolano
quanto sterzare quando il sensore davanti si accende, quanto rallentare vicino
a un mobile, quanto insistere dove il tappeto è sporco. Per migliorare il robot
giri le manopole, guardi il punteggio che ottiene e le giri di nuovo. Qualunque
regolazione dei parametri che porti il totale medio sopra $25$ è un
miglioramento.

«Agire nel modo migliore possibile» vuol dire, in definitiva, scegliere le
mosse che rendono quel punteggio il più alto possibile. Buona parte
dell'intelligenza artificiale moderna funziona, in fondo, allo stesso modo: [si
sceglie un numero da massimizzare (o un errore da rendere minimo) e si lascia
che sia la macchina a scoprire come]{.pt-matita}.

Un giro solo, però, dice poco, perché ciò che conta è come il robot pulirà le
stanze che non ha ancora visto, ad esempio il salotto con i mobili spostati o
la casa di un amico. Quei giri futuri oggi non si possono misurare. Per questo
si misurano i giri già fatti, si allena il robot su quelli e si spera che le
stanze future somiglino a quelle già viste. Quanta fiducia meriti questa
speranza è la domanda al centro del {doc}`capitolo sul machine learning
</MachineLearning/overview>`.

C'è poi un punto debole: siamo noi a scrivere quel punteggio, e il punteggio
non corrisponde mai *esattamente* a ciò che vogliamo. Un aspirapolvere premiato
per ogni briciola raccolta, se è abbastanza bravo, può scoprire che gli
conviene rovesciare il cestino e raccogliere le stesse briciole una seconda
volta. Così ottiene il punteggio più alto e sporca il salotto: ha
obbedito alla lettera, tradendo l'intenzione. Il fenomeno si chiama *reward
hacking*, e lo racconta {doc}`Esplorazione e ricompensa
</DeepReinforcementLearning/esplorazione-e-ricompensa>`, nelle pagine
sull'imparare per tentativi ed errori con le reti neurali.
`````

`````{tab} Superiore
Formalmente, descriviamo il comportamento del sistema con dei parametri
$\theta$ e ne misuriamo la qualità con un’**utilità attesa**

$$
J(\theta) = \mathbb{E}_{\xi \sim p_\theta}\!\left[\, U(\theta, \xi) \,\right],
$$

dove $\xi$ è una situazione (un esempio, un episodio), $U(\theta, \xi)$ è il
punteggio che il sistema vi ottiene e $p_\theta$ è la distribuzione delle
situazioni che il sistema incontrerà, cioè i dati che vedrà o l'ambiente in cui
agirà. Nell'apprendimento supervisionato $p_\theta = p$ non dipende dai
parametri, e $\theta$ agisce solo attraverso $U$. Nel reinforcement learning,
invece, le azioni determinano gli stati visitati: di conseguenza $p_\theta$
dipende da $\theta$, e questa dipendenza rende il gradiente di $J$ più
difficile da stimare. Massimizzare $J$ equivale a minimizzare la perdita attesa
(*loss*) $\mathcal{L}(\theta) = -J(\theta)$ e, assumendo che un ottimo esista,
si cerca

$$
\theta^\star \in \arg\max_{\theta} J(\theta) = \arg\min_{\theta} \mathcal{L}(\theta),
$$

dove $\theta^\star$ è una configurazione ottima dei parametri.

La differenza fra *ottimizzare* e *imparare* è la seguente: il valore atteso
$J$ non si può calcolare, perché la distribuzione rispetto a cui è definito è
quella dei casi futuri, l'unica a cui durante l'addestramento non si ha
accesso. In pratica si massimizza la media su $n$ situazioni già raccolte,
$\hat{J}_n(\theta) = \frac{1}{n}\sum_{i=1}^{n} U(\theta, \xi_i)$, dove le
$\xi_i$ sono estratte in modo indipendente dalla stessa $p$ (il caso
supervisionato), e si spera che nel punto di massimo $\hat{\theta}$ il valore
$J(\hat{\theta})$ sia alto.

Per un $\theta$ fissato, se $\mathbb{E}\,|U(\theta,\xi)| < \infty$, la legge
dei grandi numeri garantisce $\hat{J}_n(\theta) \to J(\theta)$. Per
$\hat{\theta}$, invece, questa garanzia non vale, perché il punto di massimo è
stato scelto proprio in base a quei dati, e in media $\hat{J}_n(\hat{\theta})$
non è inferiore a $J(\hat{\theta})$. Infatti
$\mathbb{E}\,\hat{J}_n(\hat{\theta}) \ge \mathbb{E}\,\hat{J}_n(\theta^\star) =
J(\theta^\star) \ge \mathbb{E}\,J(\hat{\theta})$. Tutto questo presuppone che i
dati futuri provengano dalla stessa $p$ dei dati raccolti; quando questa
ipotesi non vale si parla di *dataset shift*, il tema della sezione sui
{doc}`dati che cambiano </MachineLearning/dati-che-cambiano>`.

Massimizzare $\hat{J}_n$ è la minimizzazione del rischio empirico
(Vapnik): $-\hat{J}_n$ è il rischio empirico, $-J$ il rischio, e la loro
distanza è il divario di generalizzazione, di cui si occupa la {doc}`teoria
dell'apprendimento </TeoriaApprendimento/overview>`.

Nei modelli differenziabili il massimo si cerca salendo lungo il gradiente,
$\theta \leftarrow \theta + \eta\,\nabla_\theta \hat{J}_n(\theta)$, dove $\eta$
è il tasso di apprendimento. In generale, però, $\hat{J}_n$ non è concava, e la
salita si arresta in un punto stazionario, che può essere un massimo locale e
non necessariamente quello globale. In tal caso la catena di disuguaglianze sul
divario, che usa il massimo globale di $\hat{J}_n$, non è più garantita. Il
{doc}`capitolo sul machine learning </MachineLearning/overview>` studia come
misurare la distanza fra $\hat{J}_n$ e $J$, e quando fidarsene.

Questo è il quadro teorico dell’**agente razionale**
{cite}`russell2020artificial`, cioè di un sistema che sceglie le azioni che
massimizzano l'utilità attesa, date le informazioni disponibili. Osserviamo che
qui l'ottimizzazione agisce sui parametri, non direttamente sulle azioni:
$\theta$ determina il comportamento del sistema, e la configurazione ottima dei
parametri induce le scelte migliori consentite dalla famiglia di modelli
$\{f_\theta\}$ (un modello $f_\theta$ per ogni valore di $\theta$), purché
l'ottimizzazione trovi un ottimo globale.

Gran parte dei metodi di apprendimento sono varianti di questo schema. Ad
esempio, la regressione minimizza un errore quadratico medio, la
classificazione minimizza una cross-entropy, il reinforcement learning
massimizza una ricompensa cumulata attesa. [Cambiano $\mathcal{L}$ e il modo di
calcolare il minimo, non lo schema]{.pt-matita}.

Le eccezioni sono poche, e mostrano due modi di uscire da questo quadro. Le GAN
sostituiscono la minimizzazione di una funzione con l'equilibrio di un gioco
fra due reti in competizione, e allora il valore della loss non indica più se
l'addestramento procede bene.

I metodi non parametrici come il k-NN, invece, non hanno parametri da stimare
con l'addestramento e conservano i dati stessi. Si noti che «non
parametrico» non vuol dire che non ci siano numeri da scegliere (ne restano,
come il numero di vicini): vuol dire che ciò che il modello conserva cresce con
i dati, invece di essere fissato in partenza.

A queste eccezioni si aggiunge un limite del quadro stesso, dichiarato dagli
stessi autori che lo hanno reso canonico: $J$ è il punteggio che *scriviamo
noi*, non quello che vogliamo davvero, e un sistema sufficientemente capace
massimizza il primo anche a scapito del secondo. Il fenomeno si chiama *reward
hacking*, e lo tratta {doc}`Esplorazione e ricompensa
</DeepReinforcementLearning/esplorazione-e-ricompensa>`.
`````

## Perché proprio adesso

Se le regole si ricavano dagli esempi, servono molti esempi e macchine capaci
di elaborarli. Questa osservazione risponde alla domanda che tutti si fanno:
perché un campo nato negli anni Cinquanta ha dato i risultati di oggi solo dopo
il 2012? [Servivano insieme i dati, la potenza di calcolo e gli algoritmi
capaci di sfruttarli]{.pt-matita}, e per decenni è mancato almeno uno di questi
elementi.

L'AI deve molto all'informatica e all'elettronica. Le hanno dato anzitutto i
linguaggi con cui si scrivono i programmi, fra cui Python. Le hanno dato poi le
**librerie**, cioè raccolte di codice già scritto e collaudato, che si usano
invece di riscriverlo da capo (PyTorch, con cui addestreremo le reti neurali, e
TensorFlow, una libreria equivalente nata in Google). Le hanno dato infine
macchine sempre più veloci. All'inizio c'erano i processori ordinari, le CPU.
Sono venute poi le schede grafiche, le GPU, che erano nate per i videogiochi e
si sono rivelate adatte ad addestrare le reti neurali, perché eseguono
moltissimi calcoli semplici contemporaneamente. Da ultimo sono arrivati i chip
costruiti apposta per questo scopo, come le TPU di Google.

L'AI è in debito anche con Internet, che ha permesso di raccogliere i dati su
cui i modelli si addestrano, dalle grandi collezioni di immagini già
etichettate, come ImageNet, al testo del web. Dati, potenza di calcolo e
algoritmi sono arrivati insieme, e il {doc}`capitolo sul deep learning
</DeepLearning/overview>` li riprende uno per uno. Quanto contino i dati e il
calcolo, insieme alla dimensione del modello, si può anche misurare: è ciò che
fanno le leggi di scala, descritte nella {doc}`sezione sui grandi modelli
linguistici </Transformers/llm>`.

Un modo di dire corrente chiama i dati «il petrolio del nostro secolo», cioè li
descrive come un giacimento che qualcuno è andato a scavare. È più esatto
descriverli come uno scarto, perché in gran parte nessuno li produce di
proposito.

Alcuni dati, è vero, vengono prodotti apposta: una persona, ad esempio, ha
etichettato a mano le fotografie con scritto accanto «gatto», ed è un lavoro
retribuito. Sono però una piccola parte del totale, e costano molto perché sono
l'eccezione. La maggior parte dei dati è quella che lasciamo dietro di noi
mentre facciamo altro: quando cerchiamo un indirizzo, compriamo un libro,
scriviamo a un amico, guardiamo un video fino in fondo o lo interrompiamo al
secondo minuto. Questi dati sono la traccia del nostro passaggio, non il
prodotto di un'intenzione.

Di uno scarto di questo genere esiste un precedente su scala planetaria. Certi
batteri, i cianobatteri, impararono a scomporre l'acqua con la luce del sole,
per ricavarne la parte che serviva loro a produrre il proprio nutrimento: è la
fotosintesi, quella che si studia a scuola. Eliminarono ciò che restava, ed era
ossigeno {cite}`lyons2014rise`. Per i cianobatteri l'ossigeno era un
sottoprodotto; per la vita di allora, cresciuta in un mondo che non ne aveva
mai avuto, era un veleno.

Per moltissimo tempo, però, non accadde nulla. I cianobatteri cominciarono
forse tre miliardi di anni fa, ma l'aria restò com'era, perché l'ossigeno
spariva subito, consumato dalle rocce e dai gas che incontrava. Solo intorno a
due miliardi e trecento milioni di anni fa l'atmosfera cominciò a trattenerlo,
e i livelli di oggi furono raggiunti ancora molto più tardi
{cite}`lyons2014rise`: quasi ieri, su quella scala.

Nel frattempo comparve una forma di vita che respirava quello scarto, e che
dalla respirazione ricavava molta più energia di qualunque modo di vivere
precedente. Anche noi viviamo così: respiriamo, alla lettera, il rifiuto di
qualcun altro.

I dati stanno alle macchine come l'ossigeno sta a noi. Sono lo scarto del
nostro passaggio nel mondo digitale, prodotto senza volerlo e in quantità che
nessuno ha deciso, e su quello scarto è cresciuto qualcosa che ne trae il
proprio respiro. Il paragone risponde anche alla domanda «perché proprio
adesso»: come l'ossigeno, i dati sono rimasti a lungo inutilizzati, prima che
qualcosa imparasse a respirarli.

Lo scarto dei cianobatteri, prima di diventare respiro, fu un veleno, e gli
organismi che non riuscirono a conviverci non scomparvero del tutto: si
ritirarono. Quelli che l'ossigeno avvelena esistono ancora, ma soltanto dove
l'aria non arriva, nel fango dei fondali e dentro il nostro intestino.

Nel caso dei dati il veleno riguarda la privacy. Ciò che lasciamo dietro di noi
senza pensarci è ciò di cui vive qualcuno che non abbiamo scelto (di solito
un'azienda di cui non abbiamo mai sentito il nome), e i luoghi in cui non si
lascia nessuna traccia si restringono. Se ne occupa
{doc}`Privacy e robustezza </AIResponsabile/privacy-e-robustezza>`.

Il debito con l'informatica, peraltro, è stato ampiamente ripagato
{cite}`russell2020artificial`: parecchie idee nate nei laboratori di
intelligenza artificiale sono poi passate a tutta l'informatica, e oggi si
usano ovunque senza ricordarne la provenienza. La più diffusa è la gestione
automatica della memoria.

Mentre è in esecuzione, un programma chiede continuamente al computer un po’ di
spazio in cui tenere i dati su cui sta lavorando. Prima o poi quello spazio va
restituito, altrimenti si esaurisce e tutto si ferma. Per anni tenerne traccia
è stato un compito di chi programmava, e una fonte inesauribile di errori.

Intorno al 1959 John McCarthy, uno dei quattro autori della proposta di
Dartmouth, affidò quel compito al linguaggio stesso. Nacque così la *garbage
collection* («raccolta dei rifiuti»), introdotta nel Lisp, il linguaggio che
McCarthy aveva creato per scrivere programmi di intelligenza artificiale. Oggi
Python svolge lo stesso compito al posto tuo, senza che tu te ne accorga, ed è
con Python che scriveremo il primo algoritmo.
