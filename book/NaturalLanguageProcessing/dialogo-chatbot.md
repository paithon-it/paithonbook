---
titolo_ricerca: "Chatbot e dialogo: parlare con le macchine"
descrizione: "Che cosa c'è in una conversazione, le tre famiglie di chatbot,
  come si valuta un sistema di dialogo e la lezione che lascia ELIZA."
---
# Parlare con le macchine: dialogo e chatbot

Con il dialogo si torna a una storia già raccontata all'inizio,
nell’{doc}`Introduzione </Introduzione/overview>`: quella di Joseph Weizenbaum
e di ELIZA {cite}`weizenbaum1966eliza`, il programma che a metà degli anni
Sessanta conversava per iscritto con gli esseri umani. Weizenbaum rimase
sorpreso nello scoprire quante persone attribuissero sentimenti a poche pagine
di codice. L'episodio che meglio riassume quella sorpresa riguarda la sua
segretaria, che gli chiese di uscire dalla stanza per restare sola con il
programma. In un'altra occasione Weizenbaum propose di registrare le
conversazioni per poterle esaminare, e fu travolto dalle proteste di chi usava
il programma: per quelle persone registrarle voleva dire spiarle, e ciò
che avevano scritto era privato.

Sessant'anni dopo, milioni di persone conversano ogni giorno con le macchine, e
tuttavia il dialogo resta un compito che il NLP non ha ancora risolto. Una
conversazione è più di una sequenza di frasi, e i sistemi costruiti per
sostenerla appartengono a tre famiglie, che la affrontano in modi molto
diversi. Valutarli è difficile, perché a una battuta non corrisponde una sola
risposta giusta. E resta da capire perché la segretaria chiese di restare sola
con il programma.

## Che cosa c'è in una conversazione

Si potrebbe pensare che un modello capace di generare una frase sappia anche
dialogare: gli basterebbe rispondere all'ultima battuta, e poi alla successiva.
Ma [una conversazione è un'attività *congiunta*, non una sequenza di frasi
indipendenti]{.pt-matita}, e segue regole proprie, che rispettiamo senza
accorgercene. Per riconoscerle basta ascoltare una telefonata qualsiasi, come
questa:

> - Ristorante Da Mario, buonasera.
> - Buonasera. Vorrei prenotare un tavolo per domani.
> - Certo. Quanti siete?
> - Quattro. Se possibile all'aperto.
> - Mh-mh… all'aperto ne è rimasto uno solo, alle otto. Va bene?
> - Perfetto, lo prendiamo.
> - Un tavolo per quattro, domani alle otto, all'aperto. A che nome?
> - Rossi.

Le otto battute sono banali, eppure nello scambio avvengono almeno quattro cose
che nessuna delle frasi, presa da sola, contiene.

`````{tab} Elementare

Il ristoratore del Da Mario risponde al telefono tutta la sera senza mai
pensarci, eppure ogni telefonata gli chiede quattro lavori insieme.

Il primo è rispettare i **turni**. I due parlano uno alla volta senza
sovrapporsi, e nessuno dei due dice «passo», come si fa alla radio. Fra una
battuta e l'altra passa pochissimo tempo, a volte un paio di decimi di secondo e
a volte quasi niente: troppo poco per pensare una risposta da zero. Il
ristoratore, quindi, prepara la risposta mentre il cliente sta ancora parlando,
e comincia a dirla appena sente che l'altro è arrivato alla fine. La difficoltà
sta nel capire dove sia la fine. Il cliente dice «Quattro», resta un attimo in
silenzio e poi aggiunge «Se possibile all'aperto». Quel silenzio cade a metà del
suo turno: chi lo riempisse con la propria battuta gli parlerebbe sopra, e non
sentirebbe la richiesta del tavolo all'aperto.

Il secondo è agire con le parole. La frase «Vorrei prenotare un tavolo per
domani» cambia le cose nel momento stesso in cui il cliente la pronuncia: prima
non c'era nessuna richiesta per domani sera, dopo c'è. Ogni battuta compie
un'azione diversa: «Buonasera» saluta, «Quanti siete?» chiede, «Quattro»
informa, e «lo prendiamo» impegna il cliente a presentarsi domani alle otto. La
forma della frase, però, può ingannare. «Avete un tavolo per domani sera?» è
costruita come una domanda a cui si risponde sì o no, ma il ristoratore che
rispondesse «Sì» e poi tacesse avrebbe capito tutte le parole e sbagliato
l'azione.

Il terzo è controllare di essersi capiti. Quel «Mh-mh» non aggiunge niente alla
prenotazione: vuol dire «ti sto seguendo, continua». Se il ristoratore restasse
muto per dieci secondi mentre scrive sul registro, il cliente chiederebbe
«pronto? mi sente?». Alla fine il ristoratore rilegge ad alta voce l'appunto:
un tavolo per quattro, domani alle otto, all'aperto. Il cliente non lo
corregge, e da quel momento la prenotazione è un fatto accettato da tutti e
due.

Anche confermare troppo è un errore. Chi ripetesse ogni parola
(«Quattro? Quattro. All'aperto? All'aperto. Domani? Domani.») raddoppierebbe la
durata della telefonata, e a metà il cliente gli riattaccherebbe il telefono in
faccia. Chi conosce il mestiere ha già deciso che cosa confermare (il numero, il
giorno e l'ora) e lascia stare il resto: con meno conferme il cliente non si
fida, con più conferme si spazientisce.

Il quarto è capire ciò che nessuno dice. Alla domanda «Quanti siete?» il
cliente risponde «Quattro»: una parola sola, e al ristoratore basta, perché
ciascuno dei due dà per scontato che l'altro dica quanto serve, e non meno. Se
poi al tavolo si presentassero in sei, quel «Quattro» suonerebbe come uno
sgarbo, anche se nessuno aveva promesso niente.

Le parole più corte, inoltre, si appoggiano a ciò che è stato detto prima. In
«All'aperto *ne* è rimasto uno», di che cosa ne è rimasto uno? Di tavoli
all'aperto: nessuno lo ripete, perché se ne è appena parlato. In «*Lo*
prendiamo», *lo* indica proprio quel tavolo, quello delle otto. Parole come
queste si chiamano anafore, e qui il loro senso sta in una battuta
pronunciata dall'altra persona. Quando riattacca, il ristoratore ha in mente
l'intera conversazione, costruita una battuta alla volta.

`````

`````{tab} Superiore

A ciascuno dei quattro fenomeni corrisponde una letteratura specifica.

**Presa del turno** (*turn-taking*). Sacks, Schegloff e Jefferson
{cite}`sacks1974simplest` ne descrissero la sistematica: i parlanti proiettano
il punto di completamento del turno altrui, cioè lo prevedono prima che
arrivi, e si avvicendano con pause brevissime. Stivers e colleghi
{cite}`stivers2009universals` ritrovano lo stesso comportamento in tutte le
dieci lingue che studiano, con una media di 208 ms e medie per lingua che vanno
da 7 a 469 ms: il lavoro dimostra dunque che a essere universale è la brevità
della pausa, non un suo valore fisso.
Pause così brevi non bastano a pianificare una risposta da zero, e ne segue che
il parlante la pianifica *mentre* l'altro parla ancora. Per un sistema vocale
questo è un vincolo concreto: l’*endpointing*, il riconoscimento della
fine di un enunciato, deve distinguere una pausa interna al turno da una
cessione del turno.

**Atti linguistici** (*speech acts*). Austin {cite}`austin1962how` (*How to Do
Things with Words*, 1962) osservò che gli enunciati *eseguono* azioni. Una
tassonomia corrente {cite}`bach1979linguistic` distingue fra **constativi**
(affermare), **direttivi** (chiedere), **commissivi** (promettere, accettare) e
**riconoscimenti** (ringraziare). Ad esempio, «Sai l'ora?» è un atto
*indiretto*: ha la forma di una domanda sì/no, ma la funzione di un direttivo.
Un sistema di dialogo deve quindi classificare l'atto, e non solo la forma
dell'enunciato.

**Grounding**. Herbert Clark {cite}`clark1996using` descrive la conversazione
come la costruzione incrementale di un *common ground*: l'insieme delle
conoscenze che i partecipanti accettano reciprocamente. Il *grounding* è il
processo con cui i parlanti fanno entrare ogni contributo in questo terreno
comune, attraverso segnali di continuità («mh-mh», i cosiddetti
*backchannel*), ripetizioni e riformulazioni. Un sistema che non conferma mai
appare inaffidabile, mentre uno che conferma ogni dato diventa esasperante; la
politica di conferma è dunque una scelta di progetto.

**Implicature e anafora**. Grice {cite}`grice1975logic` formulò le massime
conversazionali (quantità, qualità, relazione, modo), dalle quali i parlanti
ricavano i sottintesi. Per esempio, lo scambio «Quanti siete?» «Quattro»
funziona perché la risposta fornisce esattamente l'informazione richiesta, come
prescrive la massima di quantità. I legami anaforici («ne», «lo»), inoltre,
attraversano i turni, e per risolverli serve uno stato del dialogo: le entità
menzionate, gli impegni presi, i dati accettati. Ne segue che un interlocutore
non può essere una funzione ultima-frase → risposta: deve essere una macchina
dotata di memoria.

`````

## Tre famiglie di interlocutori artificiali

In sessant'anni i sistemi di dialogo si sono distribuiti in tre famiglie: i
sistemi che rispondono **per regole**, quelli che compilano **moduli** e quelli
che **generano** la risposta parola per parola. Le tre famiglie non sono
solo tappe successive di una storia, perché sono tutte e tre ancora in uso,
spesso all'interno dello stesso prodotto.

Accanto alla terza famiglia se ne è sviluppata una affine, quella dei sistemi
*a recupero* (*retrieval-based*), che non scrivono la risposta ma la scelgono.
Fra milioni di battute già dette da persone, questi sistemi cercano quella che
si accorda meglio con la conversazione: una rete addestrata allo scopo assegna
un punteggio a ogni coppia formata dalla conversazione e da una risposta
candidata. Lowe e colleghi ne costruirono un banco di prova a partire dalle chat
di assistenza tecnica del sistema operativo Ubuntu {cite}`lowe2015ubuntu`. Un
sistema a recupero non inventa parole, perché ogni risposta che restituisce è
stata scritta da una persona, ma per la stessa ragione può solo ripetere
ciò che è già stato detto.

```{figure} ../figures/tre-famiglie-dialogo.svg
:name: fig-tre-famiglie-dialogo
:alt: "La stessa battuta del cliente, «un tavolo per quattro domani alle otto», entra in tre macchine diverse. La prima, a regole, aggancia uno schema nelle parole e rigira la frase: risponde «mi dica di più su un tavolo per quattro», e sotto è scritto che non tiene niente da parte, perché ogni battuta riparte da zero. La seconda, a moduli, riempie tre caselle su cinque (quanti quattro, che giorno domani, a che ora le venti; restano vuote dove e a che nome) e chiede la prima casella vuota, «all'aperto o dentro?»; sotto è scritto che quello che tiene da parte è il modulo mezzo pieno. La terza, generativa, scrive la risposta una parola alla volta, «certo, per quattro persone…», e sotto è scritto che quello che tiene da parte è tutto il testo che ha davanti. In fondo, che cosa fa ciascuna quando la battuta esce dal previsto: la prima risponde a vuoto, la seconda non risponde ma non inventa, la terza risponde a tutto e a volte inventa."
:width: 100%

La stessa battuta in tre macchine. Le tre si distinguono per dove tengono la
memoria della conversazione, e la riga in fondo dice che cosa fa ciascuna
quando la battuta esce dal previsto.
```

Il confronto della {numref}`fig-tre-famiglie-dialogo` mostra [che cosa distingue
i tre approcci: il modo e il luogo in cui ciascuno conserva la memoria di quanto
è stato detto]{.pt-matita}.

### Lo specchio di regole: dentro ELIZA

La prima famiglia ha un capostipite che conosciamo già. Nella {doc}`cassetta
degli attrezzi <strumenti-classici>` abbiamo visto come funziona ELIZA: il suo
meccanismo è il pattern matching, e il programma riconosce nella frase lo
schema «mi sento X» per trasformarlo in «Da quanto tempo ti senti X?». Più
precisamente, ELIZA era un sistema a copioni intercambiabili. Il copione più
celebre, DOCTOR, imitava uno psicoterapeuta di scuola rogersiana, la scuola
che, invece di dare consigli, rimanda al paziente le sue stesse parole.

Nell'articolo del 1966 Weizenbaum spiega perché scelse quel copione: il
colloquio con lo psichiatra è uno dei pochi scambi in cui uno dei due
interlocutori può fingere di non sapere quasi nulla del mondo
{cite}`weizenbaum1966eliza`. Rimandare a chi parla le sue stesse parole è una
risposta plausibile a quasi ogni affermazione, e così l'ignoranza del programma
passa inosservata. (Nei primi anni Settanta lo psichiatra Kenneth Colby
costruì il programma opposto, PARRY, che simulava un paziente paranoide; nel
1972 i due programmi furono perfino messi a conversare fra loro attraverso
ARPANET, la rete di calcolatori americana da cui sarebbe nata internet.)

Per ricostruire il meccanismo di ELIZA bastano le espressioni regolari della
stessa cassetta degli attrezzi e una piccola tabella di sostituzioni. Ecco una
mini-ELIZA in italiano:

```python
import re

# pronomi e verbi da "riflettere": la prospettiva passa da io a tu
RIFLESSI = {"mio": "tuo", "mia": "tua", "miei": "tuoi", "mie": "tue",
            "mi": "ti", "me": "te", "io": "tu",
            "sono": "sei", "ho": "hai", "posso": "puoi", "voglio": "vuoi"}

# coppie (schema, risposta): {0} e' il pezzo di frase catturato dallo schema
REGOLE = [
    (r"mi sento (.+)",            "Da quanto tempo ti senti {0}?"),
    (r"vorrei (.+)",              "Perché vorresti {0}?"),
    (r"(?:penso|credo) che (.+)", "E cosa ti fa credere che {0}?"),
    (r"tutti (.+)",               "Proprio tutti {0}? Nessuna eccezione?"),
    (r"(.+)\?",                   "Perché me lo chiedi?"),
]

def rifletti(testo):
    """Riscrive un frammento dal punto di vista dell'interlocutore."""
    return " ".join(RIFLESSI.get(parola, parola) for parola in testo.split())

def eliza(frase):
    frase = frase.lower().strip(" .!")
    for schema, risposta in REGOLE:       # la prima regola che aggancia vince
        match = re.match(schema, frase)
        if match:
            return risposta.format(*map(rifletti, match.groups()))
    return "Capisco. Vai avanti."         # ripiego: nessuno schema ha agganciato

for battuta in ["Mi sento in colpa verso mia sorella",
                "Penso che nessuno mi ascolti",
                "Il gatto nero salta sul muro"]:
    print("TU:   ", battuta)
    print("ELIZA:", eliza(battuta))

# TU:    Mi sento in colpa verso mia sorella
# ELIZA: Da quanto tempo ti senti in colpa verso tua sorella?
# TU:    Penso che nessuno mi ascolti
# ELIZA: E cosa ti fa credere che nessuno ti ascolti?
# TU:    Il gatto nero salta sul muro
# ELIZA: Capisco. Vai avanti.
```

Il programma occupa meno di trenta righe, eppure basta a produrre l'effetto. La
parte essenziale è la funzione `rifletti`, che ribalta la prospettiva del
frammento catturato: «mia sorella» diventa «tua sorella». [È proprio questo
riuso delle *tue* parole, restituite al posto grammaticalmente giusto, a creare
l'illusione di essere ascoltati]{.pt-matita}. Conta anche l'ordine delle
regole (vince la prima che riconosce la frase), e la risposta di ripiego
in fondo copre tutti gli altri casi, compreso il gatto sul muro. L'ELIZA
originale aveva più copioni, più varianti di risposta e un rudimento di
memoria, ma il principio è lo stesso.

Il limite di ELIZA sta proprio nella memoria. Quel suo rudimento era poca cosa:
il programma metteva da parte una frase per riutilizzarla quando non sapeva che
cosa dire, ma non seguiva il filo della conversazione, e a ogni battuta
ripartiva praticamente da zero. Ciò che un interlocutore conserva durante il
dialogo (chi sono io, di che cosa stiamo parlando, che cosa ci siamo già detti)
si chiama **stato del dialogo**: l'insieme delle entità menzionate, degli
impegni presi e dei dati che le due parti hanno accettato. ELIZA non ha uno
stato del dialogo, e in questo è l'esatto contrario della telefonata al
ristorante, in cui le battute riprendevano ciò che era stato detto prima.

### Il modulo da riempire: i sistemi a frame

La seconda famiglia nasce nel 1977 allo Xerox PARC, il laboratorio californiano
dove in quegli anni prendeva forma gran parte dell'informatica contemporanea,
compresa l'interfaccia grafica a finestre. L'articolo è firmato
da sei autori destinati a lasciare un segno nell'informatica e nella
linguistica computazionale: Bobrow, Kaplan, Kay, Norman, Thompson e Winograd
{cite}`bobrow1977gus`. Il loro sistema, chiamato GUS, svolgeva il ruolo di un
agente di viaggio e prenotava voli per San Diego.

Al centro del sistema c'è un modulo con delle caselle da riempire, il
**frame**. L'articolo riprende l'idea da Marvin Minsky, uno dei padri
dell'intelligenza artificiale, che a metà degli anni Settanta l'aveva proposta
per rappresentare la conoscenza. La novità di GUS è che sono quelle caselle a
guidare il dialogo. Lo stato del dialogo, che in ELIZA mancava, qui diventa un
oggetto concreto: [il modulo mezzo pieno *è* lo stato, scritto in una struttura
che si può ispezionare]{.pt-matita}. Per questo l'idea ha avuto lunga vita: la
stessa forma si ritrova, decenni dopo, nell'ossatura degli assistenti orientati
a un compito.

`````{tab} Elementare

Allo sportello l'impiegato ha davanti un modulo con queste caselle: *quanti*,
*che giorno*, *a che ora*, *dove*, *a che nome*. La conversazione gli serve a
riempirle, e questo spiega tutto il suo comportamento. Fa domande solo per
le caselle ancora vuote; e se in una battuta sola dici «un tavolo per quattro
domani alle otto», ne riempie tre in una volta, senza averle chieste e anche se
l'ordine è diverso da quello del foglio. Ogni casella accetta
solo certe risposte, e questo gli semplifica il lavoro: nella casella
*quanti* va un numero, nella casella *che giorno* va un giorno, e «domani» è un
giorno valido.

Il modulo è anche la sua memoria: a metà conversazione, ciò che gli hai detto è
scritto lì. Il ristoratore della telefonata lavorava allo stesso modo, e nella
penultima battuta rileggeva le caselle ad alta voce. Quando anche l'ultima
casella è piena, l'impiegato avvia la pratica.

Un assistente vocale fa esattamente la stessa cosa, con moduli che non si
vedono. Se gli chiedi «Che tempo fa domani a Roma?», l'assistente riconosce
*quale* modulo usare (quello delle previsioni meteo, non quello delle sveglie o
della musica) e ne compila le caselle: luogo, Roma; giorno, domani. Se dici
solo «che tempo fa?», riempie la casella del luogo con la tua posizione,
oppure te la chiede: «Per quale città?».

Un impiegato così non inventa niente: quando una casella è vuota la chiede, e
non la riempie da sé. Se qualcosa va storto si vede subito dove, perché
l'errore sta in una casella, e la casella si può rileggere. Il suo lavoro,
infine, si può misurare: a fine giornata si contano le pratiche chiuse. Il
modulo si può perfino confrontare, battuta dopo battuta, con quello compilato
correttamente, e basta una casella sbagliata perché quella battuta conti come
un errore. Per queste tre ragioni il modulo è sopravvissuto a tutto ciò che è
venuto dopo.

Il limite si vede appena la conversazione esce dalle caselle. Alla domanda
«secondo lei si sta meglio dentro o fuori?» una persona improvvisa una
risposta, mentre chi procede per caselle resta in silenzio, perché quella
risposta non ha una casella in cui andare. Per questo gli assistenti vocali
sono bravissimi dentro i loro moduli (meteo, timer, chiamate) e restano muti
appena se ne esce di un millimetro.

`````

`````{tab} Superiore

Un frame è una struttura dati composta da **slot** tipizzati. A ogni slot sono
associati una domanda, con cui il sistema ne richiede il valore, e dei vincoli
sul valore stesso (LUOGO: città; DATA: anche relativa, «domani»; PERSONE:
intero). Il dialogo è guidato dal riempimento degli slot: il sistema pone
domande per gli slot vuoti, accetta che un turno ne riempia più di uno, anche in
un ordine diverso da quello previsto (*iniziativa mista*), e agisce quando il
frame è completo. Già nel 1977 GUS gestiva date relative, ellissi e semplici
anafore.

L'erede moderno di GUS è l'architettura a stato di dialogo, una catena di
componenti specializzati:

1. Comprensione del linguaggio naturale (NLU, *natural language
   understanding*): classificazione dell’**intento**, con un classificatore di
   testo analogo a quelli usati per il sentiment, e **slot filling**, cioè
   etichettatura di sequenze con lo schema BIO, identica a quella del NER.
   Nella frase «che tempo fa domani a Roma» si ha *domani* → `B-DATA`, *Roma* →
   `B-LUOGO`, intento = `previsioni_meteo`.
2. Tracker dello stato (*dialogue state tracking*, DST): accumula gli slot
   riempiti e confermati, cioè aggiorna lo stato del dialogo. Lo si valuta con
   la *joint goal accuracy*, definita come la frazione di turni in cui
   l'insieme stimato delle coppie slot-valore coincide per intero con quello
   annotato; basta quindi uno slot sbagliato perché l'intero turno conti come
   errato {cite}`henderson2014second`.
3. Policy di dialogo (*dialogue policy*): decide l'azione del sistema
   (chiedere, confermare, eseguire).
4. Generazione del linguaggio naturale (NLG, *natural language generation*):
   produce la risposta, spesso ancora mediante *template* in cui si inseriscono
   i valori degli slot.

I punti di forza spiegano la longevità di questa architettura: il
comportamento è controllabile (il sistema non inventa risposte), gli errori
sono localizzabili e il successo del compito è misurabile. Il limite è
speculare: fuori dai frame previsti il sistema non ha nulla da dire.

`````

### Prevedere la risposta: i sistemi generativi

La terza famiglia rovescia l'approccio: invece di scrivere regole e moduli,
sfrutta le trascrizioni di milioni di conversazioni. Trattiamo la risposta come
una *traduzione* di ciò che è stato detto fino a quel momento, e usiamo lo
stesso modello della {doc}`sezione sulla traduzione <seq2seq-traduzione>`: un
*encoder*, la rete che legge la conversazione fino all'ultima battuta, e un
*decoder*, la rete che scrive la risposta. Cambiano solo i dati: al posto delle
coppie di frasi in italiano e in inglese ci sono coppie formate da una
conversazione e dalla risposta che la segue.

`````{tab} Elementare

Ricordi la tastiera del telefono che indovina la parola successiva? Immaginala
ingrandita al punto da scrivere l'intera *battuta* successiva, dopo aver letto
milioni di dialoghi veri, per esempio i sottotitoli dei film. La tastiera è
ingrandita anche dal lato della lettura: prima di scrivere rilegge tutta la
conversazione, dalla prima battuta all'ultima, perché la risposta giusta dipende
anche da ciò che è stato detto venti righe prima. Un sistema così funziona, e
già questo è sorprendente.

Se però insegni a un modello a dare *la risposta più probabile*, [impara le
risposte che vanno bene ovunque]{.pt-matita} («Non lo so», «Va bene»,
«Dipende»), che sono le più probabili proprio perché sono compatibili con tutto.
Il risultato è l'interlocutore più evasivo del mondo. Un rimedio esiste: invece
della risposta più probabile in assoluto, si cerca quella che sta bene con
questa battuta e stonerebbe con qualunque altra. «Non lo so» sta bene con tutte
le battute, e con questo criterio perde.

C'è poi un problema più profondo: un modello che ha imparato a *continuare* i
testi non è ancora un buon interlocutore. Se scrivi «come si toglie una macchia
di vino?», una continuazione molto plausibile, di quelle che si trovano su
internet, è un'altra domanda sulle macchie, e non la soluzione. Per trasformare
un ottimo completatore di frasi in un assistente che risponde serve una seconda
scuola, fatta di esempi di buone risposte e di giudizi umani. Questa scuola si
chiama *post-addestramento*, e la {doc}`sezione che le è dedicata
</Transformers/post-training>` ne descrive il funzionamento.

`````

`````{tab} Superiore

Il modello è un seq2seq: si massimizza $P(y \mid x)$, dove $x$ è la storia del
dialogo e $y$ la risposta, con la stessa fattorizzazione autoregressiva usata
nella traduzione {cite}`sutskever2014sequence`. Uno dei primi chatbot neurali
end-to-end è quello di Vinyals e Le {cite}`vinyals2015neural`, addestrato su log
di assistenza tecnica e su sottotitoli di film. Il difetto emerse subito:
[massima verosimiglianza e beam search privilegiano le risposte frequenti in
sé, probabili in quasi ogni contesto e quindi generiche]{.pt-matita} («I don't
know»).

Li e colleghi {cite}`li2016diversity` sostituiscono l'obiettivo di decodifica
con una mutua informazione pesata,
$\hat{y} = \arg\max_y \big[\log P(y \mid x) - \lambda \log P(y)\big]$, dove il
secondo termine, stimato da un modello di linguaggio addestrato sulle sole
risposte, penalizza le risposte che sono probabili indipendentemente dal
contesto. Con $\lambda = 1$ l'obiettivo coincide con la mutua informazione
puntuale; in pratica si usa $\lambda < 1$. Durante la ricerca, però, il secondo
termine penalizza anche le frasi fluenti e finisce per premiare quelle
sgrammaticate; per questo gli autori lo applicano ai soli primi token della
risposta, dove si decide se sarà generica. La variante con il
modello inverso, $(1-\lambda)\log P(y \mid x) + \lambda \log P(x \mid y)$, non
si può calcolare prima che la risposta sia completa, e viene quindi applicata
riordinando le $N$ migliori ipotesi prodotte dal beam.

Il salto di qualità arriva con la scala (modelli decoder-only pre-addestrati
su corpora web {cite}`brown2020language`), ma soprattutto con il
post-addestramento (*post-training*). Quest'ultimo riduce, senza eliminarlo, un
disallineamento di fondo: un modello di linguaggio stima
$P(\text{continuazione} \mid \text{prefisso})$, e non persegue l'obiettivo
«rispondi in modo utile e onesto». Il post-addestramento procede in due fasi
{cite}`ouyang2022training`: l’**instruction tuning**, un fine-tuning
supervisionato su coppie richiesta → buona risposta scritte da persone, e
l'RLHF (*reinforcement learning from human feedback*), in cui un modello di
ricompensa addestrato sulle preferenze umane guida l'ottimizzazione della
generazione. Questo passaggio trasforma un modello di linguaggio in un
interlocutore. I dettagli e i limiti, primo fra tutti le risposte fluenti ma
false, sono trattati nella {doc}`sezione sul post-addestramento
</Transformers/post-training>`, che segue il percorso dal pre-addestramento ai
modelli con cui oggi si conversa.

`````

## Valutare un sistema di dialogo

Come si stabilisce se un sistema di dialogo è *buono*? Per la traduzione
avevamo almeno un riferimento con cui confrontare il risultato. Nel dialogo un
riferimento del genere manca: alla domanda «Che si fa stasera?» esistono mille
risposte eccellenti che non hanno in comune una sola parola.

`````{tab} Elementare

La differenza è quella che passa fra correggere un dettato e correggere un tema.
Per il dettato esiste il testo giusto, e basta contare gli errori. Per il tema
no: due temi da dieci possono essere completamente diversi fra loro, e nessun
righello li misura; serve un giudice che li legga.

I sistemi a modulo si possono ancora correggere come un dettato. La
prenotazione è andata a buon fine, sì o no? Le caselle sono giuste una per una,
o la prenotazione è per cinque persone invece che per quattro? Quante battute
sono servite, e quante volte il cliente ha dovuto ripetersi? Le prenotazioni
riuscite e le caselle giuste devono essere molte, le battute e le ripetizioni
poche. Per ricavarne un voto unico bisogna decidere quanto pesa una battuta in
più rispetto a una casella sbagliata. Quel peso non si stabilisce a tavolino:
si chiede a chi ha prenotato quanto è rimasto soddisfatto, e si guarda che cosa
lo aveva fatto arrabbiare.

Per i chatbot aperti resta il tema. [Contare le parole in comune con una
risposta modello dice pochissimo]{.pt-matita}, perché la risposta modello è
soltanto una delle tante risposte giuste. Non basta neppure
controllare che l'italiano sia scorrevole, dato che un tema può essere scritto
benissimo e non dire niente. Per questo i chatbot si fanno conversare con
persone in carne e ossa, e si chiede ad alcuni giudici di dare un voto: le
risposte erano scorrevoli? La conversazione era coerente dall'inizio alla fine?
Veniva voglia di continuare? Spesso, invece del voto, si mettono a confronto due
conversazioni e si chiede quale delle due sia migliore, perché a questa domanda
è più facile rispondere bene.

È un metodo costoso, lento e un po’ soggettivo, ma a oggi non c'è criterio
migliore del giudizio umano per valutare una cosa fatta per gli esseri umani. Da
qualche anno i temi si fanno correggere anche da un'altra macchina, che costa
pochissimo e non si stanca; questo correttore ha però un difetto noto:
tende a dare il voto più alto al tema più lungo.

`````

`````{tab} Superiore

Per i sistemi *task-oriented* la valutazione è ancorata al compito, e le
grandezze misurate vanno lette in due versi opposti: il tasso di successo e
l'accuratezza degli slot devono essere elevati, mentre i costi del dialogo
(numero di turni, correzioni, richieste ripetute) vanno minimizzati. Il
framework PARADISE {cite}`walker1997paradise` combina queste grandezze in
un'unica misura di prestazione, una differenza pesata fra il successo del
compito e i costi:
$\mathrm{prestazione} = \alpha\, z(\kappa) - \sum_i w_i\, z(c_i)$. Qui
$\kappa$ è il coefficiente kappa di accordo fra i valori raccolti dal sistema e
quelli dello scenario, e misura il successo del compito corretto per il caso; le
$c_i$ sono i costi del dialogo; $z$ è la standardizzazione a media nulla e
varianza unitaria, che rende confrontabili grandezze espresse in unità
diverse; i pesi $\alpha, w_i$ si stimano con una regressione lineare sui
giudizi di soddisfazione degli utenti.

[Per i chatbot aperti le metriche ereditate dalla traduzione
falliscono]{.pt-matita}. La sovrapposizione con una risposta di riferimento,
misurata da metriche come BLEU {cite}`papineni2002bleu` (definito nella
{doc}`sezione sulla traduzione <seq2seq-traduzione>`), correla pochissimo con i
giudizi umani: lo mostrano Liu e colleghi {cite}`liu2016how` in un lavoro dal
titolo eloquente, *How NOT to evaluate your dialogue system*. Il motivo si
legge nella definizione stessa: BLEU conta gli $n$-grammi condivisi con il
riferimento e, poiché le risposte valide sono molte, due risposte ottime alla
stessa domanda possono non condividerne nemmeno uno. La perplessità,
d'altra parte, misura la fluidità del testo, non la qualità del dialogo.

Restano i giudizi umani, espressi su dimensioni separate (coerenza,
specificità, correttezza fattuale, interesse) oppure con un confronto a coppie.
Di recente si usano anche LLM come giudici, una pratica economica ma con
difetti documentati {cite}`zheng2023judging`: il giudice risente della
posizione in cui gli si presentano le risposte, preferisce quelle lunghe e
quelle che ha scritto lui stesso, e ha capacità di ragionamento limitate. Per
questo i suoi giudizi vanno usati con cautela.

`````

La domanda su come valutare una macchina che conversa è quella da cui era
partito Alan Turing nel 1950, con il gioco dell'imitazione
{cite}`turing1950computing` che conosciamo dall'Introduzione: se una macchina,
conversando per iscritto, si fa scambiare per una persona, la si può dire
intelligente? Il gioco va usato con prudenza, e per due ragioni opposte.

Da una parte ELIZA ha mostrato, già nel 1966, quanto poco serva perché qualcuno
attribuisca comprensione a un programma: la segretaria di Weizenbaum sapeva
benissimo di avere davanti una macchina. Superare la prova, quindi, misura
anche quanto siamo disposti a concedere comprensione, e non la dimostra.
Dall'altra parte, neppure fallire la prova dimostra qualcosa: il gioco
premia la capacità di sembrare una persona, che è un'abilità a sé, e un sistema
può essere bravissimo a rispondere e pessimo a fingersi qualcun altro. Per
questo il test di Turing resta un esperimento mentale che ha fondato il campo,
e non un criterio per giudicare un sistema di dialogo.

## La lezione di Weizenbaum

Resta l'ultima domanda: perché la segretaria chiese di restare sola con il
programma? Ciò che le accadde oggi ha un nome, **effetto ELIZA**: è la
tendenza, robusta e quasi automatica, ad attribuire comprensione e intenzioni a
qualunque cosa parli la nostra lingua. Si tratta di un riflesso, che si spiega
con la storia della nostra specie: per tutta la sua esistenza l'unica sorgente
di linguaggio fluente sono stati gli altri esseri umani.

Weizenbaum ne fu così turbato da cambiare mestiere: da costruttore di programmi
divenne un loro critico. Nel libro che scrisse dieci anni dopo, *Computer Power
and Human Reason* {cite}`weizenbaum1976computer`, raccontò di non aver mai
immaginato «che esposizioni brevissime a un programma per calcolatore
relativamente semplice potessero indurre un pensiero delirante potente in
persone del tutto normali». Più di tutto lo scandalizzò la proposta, avanzata
da psichiatri veri, di usare programmi come il suo per la psicoterapia su larga
scala. La sua tesi viene spesso ridotta a un generico allarme, ma era precisa:
la ragione strumentale, quella che calcola, «può prendere decisioni, ma fra
decidere e scegliere c'è tutta la differenza».

Decidere, in questo senso stretto, significa trovare la risposta giusta secondo
un criterio che qualcuno ha già fissato: qual è la strada più corta, se un conto
torna, quale fra mille documenti contiene una certa parola. È un'operazione di
calcolo, e la si delega volentieri a una macchina. Scegliere è un'altra cosa:
vuol dire stabilire se un ragazzo va bocciato, se una persona è pericolosa, se
una certa cura conviene a un certo paziente. In questi casi non esiste un
criterio scritto da nessuna parte; ci sono un giudizio, un'esperienza di vita e
una responsabilità di cui qualcuno risponde, e per Weizenbaum una scelta di
questo tipo non si riduce a un calcolo. La domanda giusta, diceva, [non è cosa
le macchine *possono* fare, ma cosa *dobbiamo* affidare loro]{.pt-matita}.

Oggi la questione è diventata concreta su tre fronti, e va trattata con
sobrietà: senza allarme, ma anche senza alzate di spalle.

- Antropomorfizzazione, cioè la nostra abitudine ad attribuire qualità umane a
  ciò che umano non è, dal cane di casa all'automobile che «non vuole partire».
  I sistemi attuali sono incomparabilmente più fluenti di ELIZA, e la fluidità
  amplifica l'effetto. Scambiare la forma del linguaggio per comprensione è
  l'errore da cui mette in guardia la critica dei «pappagalli stocastici»
  {cite}`bender2021dangers`. Secondo questa critica i sistemi sono come un
  pappagallo, che ripete ciò che ha sentito, sceglie di volta in volta secondo
  le probabilità che ha imparato, e non sa che cosa sta dicendo. Né si tratta
  solo di un equivoco filosofico. Quando un chatbot dice «io», ha un nome
  proprio e finge di esitare come farebbe una persona, non è soltanto il
  bersaglio di questo riflesso: lo asseconda, per scelta di chi lo ha
  costruito.
- Privacy. Chi protestò contro la registrazione delle conversazioni con ELIZA
  era in anticipo di sessant'anni. A un interlocutore che non giudica si
  confidano cose che non si scriverebbero in un modulo, e oggi quelle
  conversazioni sono dati, che possono essere conservati, riletti e usati per
  addestrare altri modelli. La riservatezza che l'utente percepisce e quella
  effettiva raramente coincidono.
- Dipendenza emotiva. Esistono applicazioni progettate per fare compagnia, con
  milioni di utenti. Un interlocutore disponibile a ogni ora, mai stanco e mai
  in disaccordo può dare un sollievo reale a chi è solo. Può però anche
  abituarlo a qualcosa di ingannevole, perché una relazione senza attriti e
  senza i bisogni dell'altro non somiglia a nessuna relazione umana. Gli
  effetti, soprattutto sulle persone fragili, sono una questione di ricerca
  ancora aperta.

Niente di tutto questo rende i sistemi di dialogo dannosi in sé: offrono
servizi accessibili a chi non sa usare un'interfaccia, prestano assistenza a
qualunque ora, aiutano a studiare. Weizenbaum non chiedeva di vietarli; voleva
ricordare che la scelta di che cosa affidare a una macchina che parla spetta a
noi, e va fatta a occhi aperti, sapendo che dall'altra parte non c'è nessuno,
per quanto forte sia l'impressione contraria.

Siamo partiti dalle espressioni regolari e siamo arrivati ai modelli che
conversano. Lungo la strada abbiamo visto il gatto nero saltare sul muro in
tutti i modi in cui una macchina lo può rappresentare: come conteggi in un
sacchetto, come punti su una mappa di significati, come un riassunto che scorre
dentro una rete che legge le parole in fila (e che l'attenzione permette di
riguardare parola per parola), come cartellini attaccati a ogni parola, come
scatole e come frecce.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Una conversazione non è una sequenza di frasi. Ci si dà il turno senza
  sovrapporsi; con le parole si compiono azioni («avete un tavolo per domani
  sera?» non è una domanda a cui rispondere sì); ci si conferma di continuo che
  si sta seguendo (il «mh-mh» del ristoratore, e l'appunto riletto ad alta
  voce); e le parole piccole («ne», «lo») prendono il loro senso dalle battute
  già dette. Per dialogare non basta capire l'ultima frase: bisogna ricordare
  l'intera conversazione.
- Gli interlocutori artificiali appartengono a tre famiglie, tutte e tre ancora
  in uso. I sistemi a regole, come ELIZA, riconoscono uno schema nelle tue
  parole e te le restituiscono trasformate; non hanno memoria della
  conversazione (al più una frase di riserva) né conoscenza del mondo. I
  sistemi a moduli, come l'impiegato allo sportello, riempiono le caselle di un
  formulario e fanno domande solo per quelle vuote: sono ancora l'ossatura
  degli assistenti vocali, bravissimi dentro il modulo e muti appena se ne esce
  di un millimetro. I sistemi generativi scrivono la risposta parola per
  parola, dopo aver letto milioni di dialoghi.
- Un modello che ha imparato a *continuare* i testi non sa ancora *rispondere*:
  per questo serve una seconda scuola, fatta di esempi di buone risposte e di
  giudizi umani, ed è l'argomento della {doc}`sezione sul post-addestramento
  </Transformers/post-training>`.
- Il dettato e il tema: un sistema a moduli si corregge come un dettato (la
  prenotazione è andata a buon fine, sì o no?), un chatbot aperto come un tema,
  e per il tema serve un giudice che legga. Il giudizio umano è costoso e un
  po’ soggettivo, ma per una cosa fatta per gli esseri umani non c'è criterio
  migliore. Il gioco di Turing, in cui una macchina deve farsi scambiare per
  una persona, misura anche quanto siamo disposti a crederci.
- L’effetto ELIZA: attribuiamo comprensione a qualunque cosa parli la nostra
  lingua, e lo facciamo per riflesso, non per ingenuità. Il monito di
  Weizenbaum è più attuale del suo programma: bisogna sapere che dall'altra
  parte non c'è nessuno, per quanto forte sia l'impressione contraria.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Una conversazione non è una sequenza di frasi: la presa del turno, gli atti
  linguistici (dire è fare: «sai l'ora?» non chiede un sì/no), il grounding (i
  segnali di conferma reciproca), le implicature e i legami anaforici
  richiedono uno *stato del dialogo* (entità menzionate, impegni presi, dati
  accettati), cioè una memoria che attraversa i turni.
- Tre famiglie: sistemi a regole (ELIZA {cite}`weizenbaum1966eliza`: parole
  chiave ordinate per rango, regole di decomposizione e ricomposizione,
  riflessione dei pronomi; una frase messa da parte per riutilizzarla, ma
  nessuno stato del dialogo), sistemi a frame (GUS {cite}`bobrow1977gus`: slot
  da riempire con domande mirate; ancora l'ossatura degli assistenti vocali) e
  sistemi generativi (dal seq2seq agli LLM).
- Un modello di linguaggio impara a *continuare* i testi, e impara a
  *rispondere* con il post-addestramento (instruction tuning e RLHF
  {cite}`ouyang2022training`), trattato nella {doc}`sezione dedicata
  </Transformers/post-training>`.
- Valutare il dialogo è difficile perché non esiste *la* risposta giusta: per i
  sistemi a frame si misura il successo del compito (e la *joint goal accuracy*
  per il tracker dello stato), per i chatbot aperti servono giudizi umani. Le
  metriche di sovrapposizione (BLEU {cite}`papineni2002bleu`) non sono
  adeguate, perché due risposte ottime possono non condividere un $n$-gramma;
  il test di Turing {cite}`turing1950computing` è una cornice storica, non una
  metrica.
- L’effetto ELIZA (attribuire comprensione a ciò che parla) è il riflesso su
  cui i chatbot fanno leva, volenti o nolenti: il monito di Weizenbaum
  {cite}`weizenbaum1976computer` su antropomorfizzazione, privacy e deleghe da
  non concedere è più attuale del suo programma.
```
`````

Al {doc}`capitolo sui Transformer </Transformers/overview>` passano alcuni
elementi precisi: il testo suddiviso in token e rappresentato da embedding, la
previsione della parola successiva e il meccanismo di attenzione, nato nella
traduzione. Restano aperti i problemi che nessuna architettura risolve
da sola: che cosa conta come risposta giusta quando le risposte accettabili
sono molte, e come si valuta una macchina che parla.