---
titolo_ricerca: "Natural language processing: dalle regole ai LLM"
descrizione: "Che cos'è il natural language processing: perché il linguaggio è
  difficile, i compiti tipici e la storia dalle regole scritte a mano fino ai
  Transformer."
---
# Natural Language Processing

```{image} ../figures/aperture/natural-language-processing.png
:class: pt-apertura only-light
:width: 100%
:alt: Due fumetti vuoti uno di fronte all'altro, uniti al centro da un ingranaggio.
```

```{image} ../figures/aperture/natural-language-processing-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Due fumetti vuoti uno di fronte all'altro, uniti al centro da un ingranaggio.
```

Duecentocinquanta voci di vocabolario, fra radici e desinenze, e sei regole di
grammatica: con questi soli strumenti un calcolatore tradusse dal russo
all'inglese, davanti alla stampa, più di sessanta frasi. Era il 7 gennaio 1954,
a New York, e la dimostrazione era opera di un gruppo di ricercatori della
Georgetown University e di IBM {cite}`hutchins2004georgetown`. Leon Dostert,
uno dei due responsabili del progetto, si spinse a prevedere che nel giro di
cinque anni, forse di tre, la traduzione per via elettronica sarebbe diventata
un fatto compiuto in settori importanti e per più lingue.

Gli anni necessari furono molti di più. La lezione che se ne ricava vale ancora
oggi: il linguaggio umano ci sembra semplice perché lo usiamo senza sforzo, ma
per una macchina è uno dei problemi più difficili che esistano.

Il **Natural Language Processing** (NLP, elaborazione del linguaggio naturale)
è la disciplina che insegna ai computer a leggere, capire e produrre testo. Il
linguaggio si dice «naturale» per distinguerlo dai linguaggi *artificiali* come
Python, che abbiamo progettato noi in modo che ogni istruzione abbia un solo
significato. In italiano o in inglese, al contrario, una stessa frase può avere
più di un significato.

## Perché il linguaggio è così difficile

`````{tab} Elementare

Prendi la frase «Ho visto un uomo con il binocolo». Chi ha il binocolo: tu, che
guardavi, oppure l'uomo che hai visto? Nessuna delle due letture è sbagliata. La
frase è ambigua, cioè si può intendere in più di un modo, e solo il contesto
permette di scegliere fra l'una e l'altra.

Dal contesto dipende anche il senso delle singole parole: «campo» ha un senso
in «campo di grano», un altro in «campo magnetico», un altro ancora in «campo
da calcio». Con i sinonimi succede il contrario: «auto», «macchina» e
«vettura» indicano lo stesso oggetto, e un computer deve capirlo.

Ci sono poi parole brevi, come i pronomi, che da sole non significano niente e
prendono il significato da ciò che è già stato detto. Nella frase «Marco ha
preso il libro e l'ha letto», quel «l’» è il libro, ma per saperlo bisogna
ricordare la prima metà della frase. Questo rimando all'indietro si chiama
**anafora**, e può arrivare anche più lontano: in un dialogo, ad esempio,
queste parole prendono il significato non dalla frase in cui si trovano, ma da
una battuta detta prima da un'altra persona.

Infine c'è l’ironia: se dico «che bella giornata» mentre diluvia, intendo
l'esatto contrario. Nessuna di queste cose è scritta nelle parole: si legge tra
le righe, ed è lì che una macchina si trova in difficoltà.

[Non esiste una regola che, data una frase, ne restituisca il
significato]{.pt-matita}, e nemmeno tu ne hai una. Davanti alla frase del
binocolo scegli la lettura che ti sembra più naturale, e ti sembra più naturale
perché nella tua vita hai già sentito migliaia di frasi simili. Una macchina
addestrata sui testi fa lo stesso: valuta le letture possibili tenendo conto
delle parole che stanno intorno, e sceglie quella che le sembra più probabile.
La sua scelta è una scommessa, e ogni tanto la perde.

`````

`````{tab} Superiore

La difficoltà del linguaggio si può ricondurre ad alcuni fenomeni ricorrenti:

- Ambiguità a più livelli. L'ambiguità è *lessicale* quando un termine ha più
  sensi: la scelta di quello giusto è il compito noto come disambiguazione del
  senso (*word sense disambiguation*). È *sintattica* quando riguarda la
  struttura della frase: "Ho visto un uomo con il binocolo" ammette due alberi
  di parsing diversi, che differiscono per l'attacco del sintagma
  preposizionale (*prepositional phrase attachment*).
- Dipendenza dal contesto. Il significato di un token è funzione della
  finestra di testo che lo circonda. I pronomi, inoltre, vanno ricondotti ai
  loro antecedenti, che possono essere anche lontani: è il problema della
  risoluzione dell’*anafora*.
- Sinonimia e polisemia. Forme diverse possono avere lo stesso senso
  (*auto*, *macchina*, *vettura*), e una stessa forma può avere più sensi
  (*campo*): la relazione tra stringhe e significati è quindi molti-a-molti.
- Pragmatica. Per interpretare ironia, sarcasmo e implicature occorre conoscere
  il mondo e l'intenzione del parlante, e questa conoscenza non si ricava dalla
  sola sintassi.

La conseguenza pratica è che [il testo non determina la propria
interpretazione]{.pt-matita}: la stessa stringa ne ammette più d'una, e quale
sia quella valida dipende dal contesto e da ciò che il lettore sa del mondo.
Poiché nessuna regola scritta a mano copre tutti i casi, il NLP moderno stima
dai dati una distribuzione di probabilità sulle interpretazioni,
$P(\text{interpretazione} \mid \text{testo}, \text{contesto})$, e sceglie
l'interpretazione più probabile.

`````

## I compiti tipici

Il NLP non è un problema unico ma una famiglia di compiti, e quattro di questi
ricorrono di continuo.

- Classificazione e analisi del sentimento (*sentiment analysis*): si assegna
  un'etichetta a un testo. Serve a stabilire se un messaggio è spam oppure no,
  se una recensione è positiva o negativa, se un'email va inoltrata allo
  sportello "reclami" o allo sportello "fatturazione".
- Traduzione automatica (*machine translation*): si riscrive una frase in
  un'altra lingua conservandone il senso. È il compito della dimostrazione di
  Georgetown del 1954.
- Riconoscimento di entità nominate (*Named Entity Recognition*, NER): si
  individuano nel testo persone, luoghi, organizzazioni e date. Nella frase
  "Enrico Fermi nacque a Roma nel 1901", un sistema NER etichetta *Enrico
  Fermi* come persona, *Roma* come luogo e *1901* come data.
- Question answering: si risponde a una domanda posta in linguaggio naturale,
  estraendo la risposta da un testo oppure generandola. Spesso, prima di
  rispondere, occorre individuare in un archivio il testo pertinente: questo
  passaggio si studia insieme ai Transformer, in {doc}`Cercare per rispondere:
  retrieval e RAG </Transformers/rag>`.

Questi compiti sono diversi fra loro, e per decenni ciascuno ha richiesto un
programma apposito: uno per lo spam, uno per la traduzione, uno per le entità.
I grandi modelli di linguaggio li hanno quasi unificati, grazie a un principio
semplice che discende dal modo in cui vengono addestrati.

Un **modello di linguaggio** (*language model*) è un programma che nessuno ha
scritto istruzione per istruzione. Lo si addestra, su un'enorme raccolta di
documenti, a prevedere come prosegue un testo. Di solito segue un secondo
addestramento, basato sugli esempi e sulle preferenze di valutatori umani, che
gli insegna a seguire le istruzioni. [La sua funzione resta quella di continuare
un testo: per questo ogni compito si riscrive in modo che la risposta sia la
continuazione]{.pt-matita}.

Ad esempio, anche quando gli si chiede «questa email è spam?», il modello
riceve in realtà un testo da completare: «Email: *vinci subito un premio*.
Questa email è spam? Risposta:». La parola con cui lo continua è la risposta.
Allo stesso modo, per ottenere una traduzione non gli si chiede di tradurre:
gli si dà il testo «Italiano: *il gatto nero salta sul muro*. Inglese:», e la
continuazione è la frase tradotta. In entrambi i casi il programma e i suoi
parametri restano gli stessi, e cambia soltanto il testo che il modello riceve.

## Una parabola storica: dalle regole ai Transformer

Ai grandi modelli di linguaggio si è arrivati in quattro tappe, riassunte nella
{numref}`fig-nlp-storia`. [Da una tappa all'altra cambia sempre la stessa cosa:
chi inserisce nel programma la conoscenza della lingua]{.pt-matita}. All'inizio
è un linguista, che scrive le regole a mano; alla fine è il testo stesso, da cui
il programma la ricava. L'ultima tappa prende il nome da un'architettura, il
*Transformer*, che è alla base di quasi tutti questi modelli.

```{figure} ../figures/nlp-parabola-storica.svg
:name: fig-nlp-storia
:alt: "Linea del tempo con quattro tappe: regole (anni '50-'80), grammatiche scritte a mano; statistica (anni '90-2000), conteggi su grandi raccolte di testo; reti neurali (dal 2013), word2vec ed embedding densi; Transformer (dal 2017), attention, BERT, GPT. In basso una scritta: meno regole scritte a mano, più conoscenza appresa dai dati."
:width: 90%

Quattro stagioni del NLP. A ogni passaggio la conoscenza linguistica scritta a
mano lascia spazio a programmi che la ricavano dai testi.
```

`````{tab} Elementare

La prima tappa è quella delle regole. All'inizio si provò a spiegare la lingua
alla macchina una regola alla volta, con liste di parole e grammatiche compilate
a mano dai linguisti. Il metodo funzionava sulle frasi semplici, ma le eccezioni
dell'italiano sono infinite, e le regole che dovevano tenerne conto diventavano
ingestibili.

La seconda tappa è quella dei conteggi. Invece di dire alla macchina *come*
funziona la lingua, le si fa leggere una quantità enorme di testo e si lascia
che ne noti le regolarità: dopo "buon" viene spesso "giorno", raramente "sasso".
Con la diffusione di internet il testo disponibile è diventato praticamente
infinito.

Il solo testo, così com'è, non bastava però per ogni compito. Per insegnare
alla macchina a riconoscere i verbi, qualcuno doveva prima segnarli a mano in
migliaia di frasi, e per la traduzione servivano testi già tradotti da persone.
Il lavoro a mano si era soltanto spostato, dalla scrittura delle regole alla
preparazione degli esempi.

La terza tappa è quella della mappa delle parole: i programmi hanno cominciato
a rappresentare ogni parola con qualche centinaio di numeri. Questi numeri sono
coordinate, come la latitudine e la longitudine di un luogo sulla carta
geografica, e fanno di ogni parola un punto su una mappa. Con due soli numeri la
mappa si potrebbe disegnare su un foglio. Con trecento non si può più
disegnare, ma le distanze fra i punti si possono ancora misurare, e due punti
vicini corrispondono a due parole affini.

Il programma disegna la mappa con una regola semplice: mette vicine le parole
che nei testi compaiono accanto alle stesse parole. "Re" e "regina" si trovano
negli stessi contesti (dopo "il" e "la", vicino a "trono", "corona", "regno"),
quindi finiscono uno accanto all'altra.

La quarta tappa comincia nel 2017. Fino ad allora un programma leggeva la frase
una parola alla volta, in ordine, e a ogni passo portava con sé un riassunto di
ciò che aveva già letto. Poi è arrivato un modello che guarda la frase tutta
insieme e decide, per ciascuna parola, quali delle altre contano per capirla:
si chiama Transformer.

Rispetto alla lettura in ordine cambiano due cose. La prima riguarda le frasi
lunghe: con il riassunto, l'inizio della frase sbiadisce mentre si va avanti.
Guardando tutta la frase insieme, invece, una parola può collegarsi a quella
che sta venti parole indietro come se le fosse accanto. La seconda riguarda il
tempo: leggere in sequenza obbliga ad aspettare, perché la centesima parola non
si può trattare prima della novantanovesima. Chi guarda tutta la frase insieme
lavora su tutte le parole nello stesso momento, e così si è potuto far leggere a
queste macchine molto più testo di prima.

`````

`````{tab} Superiore

La storia del NLP si divide in quattro fasi ({numref}`fig-nlp-storia`):

1. Sistemi a regole (anni '50–'80). Si usano grammatiche formali e basi di
   conoscenza scritte a mano, secondo l'approccio della *symbolic AI*. Questi
   sistemi sono fragili fuori dal dominio previsto e costosi da mantenere.
2. Metodi statistici (anni '90–2000). Si passa a modelli probabilistici stimati
   da corpora: gli $n$-gram per il *language modeling*, su testo grezzo; gli
   Hidden Markov Model per il *part-of-speech tagging*, su dati annotati a
   mano; la traduzione statistica, appresa da testi paralleli con
   l'allineamento fra parole. Il principio diventa quello di imparare dai dati.
3. Reti neurali (dal ~2013). Le parole diventano vettori densi (*embedding*).
   Il modello di linguaggio neurale di Bengio e colleghi
   {cite}`bengio2003neural` li apprendeva già; word2vec
   {cite}`mikolov2013efficient` ne ha diffuso l'uso, collocando ogni parola in
   $\mathbb{R}^d$ in modo che il prodotto scalare rifletta la similarità
   semantica. Le reti ricorrenti (RNN, LSTM) modellano le sequenze.
4. Transformer (dal 2017). L'articolo *Attention Is All You Need*
   {cite}`vaswani2017attention` sostituisce la ricorrenza con il meccanismo di
   *self-attention*, che rende possibili il calcolo in parallelo e la gestione
   di dipendenze a lungo raggio. Da questa architettura derivano BERT, la
   famiglia GPT e i moderni *large language model*.

In sintesi, da una fase alla successiva la conoscenza linguistica inserita a
mano si riduce, e al suo posto subentrano rappresentazioni apprese direttamente
dal testo.

`````

## Dagli strumenti alle reti

In questo capitolo partiamo dagli strumenti classici. Le *espressioni regolari*
servono a cercare in un testo tutte le sequenze di caratteri che hanno una certa
forma. La *normalizzazione* ripulisce il testo, in modo che due varianti della
stessa parola non contino come vocaboli diversi. La *distanza di edit* misura
quanto due parole si somigliano, ed è lo strumento su cui si basa il correttore
del telefono.

Il passo successivo è trasformare il testo in numeri. Prima lo si divide in
unità (la *tokenizzazione*), poi si contano le occorrenze di ogni unità (il
*bag-of-words*, il "sacchetto di parole"); infine a ogni parola si assegna un
vettore di coordinate, che la colloca vicino alle parole affini (gli
*embedding*).

A quel punto affrontiamo i compiti, uno alla volta.

- Assegnare un'etichetta a un testo intero (spam o non spam, recensione
  entusiasta o stroncatura): i due metodi che useremo si chiamano *Naive Bayes*
  e *regressione logistica*.
- Prevedere quale parola seguirà, come fa la barra dei suggerimenti del
  telefono: lo fanno i modelli *n-gram*.
- Ricordare ciò che si è letto prima, con le reti che leggono una parola dopo
  l'altra e tengono aggiornato un riassunto: sono le *reti ricorrenti*.
- Tradurre: una rete legge la frase in una lingua e una seconda rete la
  riscrive nell'altra. La coppia si chiama *encoder–decoder*, e fra le due reti
  si inserisce l’*attenzione*, il meccanismo da cui nasceranno i Transformer.
- Individuare la categoria grammaticale di ogni parola (nome, verbo, articolo) e
  riconoscere i nomi di persona, i nomi di luogo e le date: questi compiti si
  chiamano *POS tagging* e *NER*. Per entrambi la sequenza di etichette più
  probabile si trova con un procedimento del 1967, l’*algoritmo di Viterbi*.
- Ricostruire la struttura di una frase, cioè stabilire quali parole vanno
  insieme e chi fa che cosa a chi: è il *parsing*.
- Parlare con le macchine: sono il dialogo e i chatbot, e con loro si chiude il
  cerchio aperto da ELIZA nell'Introduzione.

Tutti gli esempi sono scritti in Python, con `scikit-learn` e PyTorch, e la
lingua di lavoro resta l'italiano.

Dopo questi compiti rimane l'ultima tappa, il Transformer, cioè l'architettura
che ha cambiato non solo il NLP ma buona parte dell'AI contemporanea. Si passa
così da un calcolatore che nel 1954 traduceva a fatica una sessantina di frasi a
modelli che oggi traducono, riassumono e conversano. Se questi modelli
«capiscano» ciò che leggono e scrivono è una domanda ancora aperta.

Un modello addestrato soltanto su testo non ha mai visto un gatto, aperto una
porta o avuto fretta: della parola *gatto* sa soltanto dove compare rispetto a
tutte le altre, e non sa nulla di ciò a cui la parola si riferisce. Emily Bender
e Alexander Koller sostengono che dalla sola forma delle frasi non si possa
arrivare al significato {cite}`bender2020climbing`. È una tesi, contestata da
altri, e i modelli che ricevono anche immagini e suoni la mettono alla prova.
Ciò che un modello di solo testo sa è comunque una conoscenza reale e
misurabile, anche se di tipo diverso dalla nostra.
