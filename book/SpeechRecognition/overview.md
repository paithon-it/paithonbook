---
titolo_ricerca: "Speech recognition: dalla voce al testo"
descrizione: "Come una macchina trascrive il parlato: perché è un problema
  difficile, la storia da Audrey a Whisper e i passi della catena di
  riconoscimento."
---
# Speech Recognition: dalla voce al testo

```{image} ../figures/aperture/speech-recognition.png
:class: pt-apertura only-light
:width: 100%
:alt: Un microfono d'epoca sull'asta, con le onde della voce che diventano una fila di punti.
```

```{image} ../figures/aperture/speech-recognition-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un microfono d'epoca sull'asta, con le onde della voce che diventano una fila di punti.
```

Nel 1952, nei laboratori della Bell Telephone, un apparecchio ingombrante
imparò a riconoscere le cifre da zero a nove pronunciate ad alta voce. Era
fatto di valvole e relè, i componenti dell'elettronica di allora: le valvole
erano bulbi di vetro con dentro un filamento incandescente, i relè interruttori
comandati da un segnale elettrico. Lo chiamarono poi **Audrey**, e aveva un
limite quasi comico: funzionava con la voce di una sola persona, che poteva
parlare a velocità normale ma doveva separare nettamente ogni cifra dalla
successiva con una pausa. Se due cifre erano pronunciate di seguito, senza
pausa, Audrey non le riconosceva più.

Settant'anni dopo diciamo al telefono "metti la sveglia alle sette" mentre
carichiamo la lavastoviglie, e in una frazione di secondo la frase diventa
testo, e poi un'azione. Fra questi due momenti sta la storia del
**riconoscimento vocale automatico**, in inglese *Automatic Speech
Recognition*, o ASR.

Il {doc}`capitolo sull'audio </Audio/overview>` ha già costruito gli strumenti
per trattare il suono, e qui li applichiamo alla voce. In questo capitolo
definiamo il compito, vediamo perché è difficile e ripercorriamo la storia da
Audrey a Whisper. Descriviamo poi le tappe che il suono attraversa dal microfono
al testo, e chiudiamo con le applicazioni in cui il riconoscimento vocale si
incontra.

## Che cosa fa, in fondo

Il compito del riconoscimento vocale si enuncia facilmente: dato un segnale
audio, restituire le parole che contiene.

`````{tab} Elementare

Ascolti una registrazione e la trascrivi a mano. Ricevi un flusso continuo di
suono, con i suoi alti, i suoi bassi e le sue pause, e produci una riga di
parole scritte. Dieci secondi di registrazione diventano una ventina di parole,
e [nessuno ti dice quanti centesimi di secondo tocchino a ciascuna]{.pt-matita}.
Dove il parlato è impastato torni indietro e riascolti, provi due letture
possibili e scrivi quella che ti convince di più. Un riconoscitore vocale fa lo
stesso lavoro: riceve in ingresso l'onda sonora catturata dal microfono e
produce in uscita del testo. Del significato non capisce niente: il suo compito
finisce quando ha scritto le lettere giuste.

`````

`````{tab} Superiore

Formalmente l'ASR è un problema di **trasduzione di sequenze** (*sequence
transduction*): data una sequenza di vettori acustici
$\mathbf{X} = (\mathbf{x}_1, \dots, \mathbf{x}_T)$, cerchiamo la sequenza di
parole $\hat{W}$ più probabile,

$$
\hat{W} = \arg\max_{W} P(W \mid \mathbf{X}).
$$

La sequenza $\mathbf{X}$ è tipicamente lunga centinaia o migliaia di passi, uno
ogni dieci millisecondi circa, mentre $W$ conta poche decine di parole. Ingresso
e uscita hanno lunghezze molto diverse, e i loro elementi non si
corrispondono uno a uno. [Gestire questo disallineamento temporale è il cuore
tecnico del problema]{.pt-matita}.

`````

## Perché è difficile

La prima difficoltà è che nessuno pronuncia due volte la stessa parola allo
stesso modo. La voce cambia da una persona all'altra, nel timbro, nell'accento e
nella velocità, e cambia anche con lo stato d'animo e con il raffreddore. A
queste differenze si aggiunge il rumore di fondo: il traffico, la musica, altre
voci sovrapposte.

C'è poi la **coarticolazione** (*coarticulation*), il fenomeno per cui ogni
suono è modificato da quelli che gli stanno accanto. Ad esempio, la "n" di *un
cane* non è la stessa "n" di *un pane*, perché mentre la si pronuncia la bocca
si sta già preparando al suono che segue. Esistono inoltre gli **omofoni**,
parole diverse che si pronunciano allo stesso modo, come *l'ago* e *lago*: solo
il contesto della frase permette di capire quale delle due sia quella giusta.

Infine, nel segnale che arriva dal microfono non ci sono spazi fra le parole,
perché il parlato è un flusso continuo: stabilire dove finisce una parola e dove
comincia la successiva è già metà del lavoro.

## Da Audrey a Whisper: una breve storia

I primi sistemi, fino agli anni Settanta, lavoravano per somiglianza. Tenevano
in memoria una registrazione di ogni parola del loro piccolo vocabolario e,
quando arrivava un suono, cercavano la registrazione più simile, allungando o
comprimendo il suono nel tempo per farlo combaciare con essa. L'operazione ha un
nome che ogni tanto si incontra ancora, *dynamic time warping*, «deformare il
tempo». Il metodo andava bene soltanto per pochissime parole e un solo
parlante: ogni parola nuova andava registrata, e la voce di un'altra persona
somigliava poco alla registrazione.

Il salto di qualità maturò negli anni Settanta all'IBM e a Carnegie Mellon, e
nel decennio seguente il nuovo metodo divenne la norma. [Arrivò da due idee,
non da macchine più potenti]{.pt-matita}. La prima fu smettere di ragionare per
parole intere e ragionare invece per **fonemi**, i suoni minimi che distinguono
una parola da un'altra: *pane* e *cane*, ad esempio, differiscono per un fonema
solo. Le parole di una lingua, infatti, sono centinaia di migliaia, mentre i
fonemi sono qualche decina, e una parola mai sentita prima è comunque fatta di
fonemi già sentiti. La seconda idea fu dividere il lavoro fra due giudizi
distinti.

`````{tab} Elementare

Una parte del sistema giudica *quanto questo suono somiglia alla parola
«cane»*. Un'altra parte, che ha letto una quantità enorme di testo italiano,
giudica *quanto è plausibile la frase «il cane abbaia» rispetto a «il cane
abbaglia»*. La trascrizione finale è quella che convince di più le due parti
insieme: se una delle due la trova quasi impossibile, difficilmente basta che
l'altra la lodi. Per questo il contesto permette di distinguere parole che
suonano quasi uguali, e anche gli omofoni, che suonano proprio uguali: il suono
da solo non basta, e serve sapere quali frasi hanno senso.

`````

`````{tab} Superiore

Applicando il teorema di Bayes, il problema si scompone secondo il classico
modello del *canale rumoroso* (*noisy channel*):

$$
\hat{W} = \arg\max_{W}\
\underbrace{P(\mathbf{X} \mid W)}_{\text{modello acustico}}\
\underbrace{P(W)}_{\text{modello di linguaggio}}.
$$

Il denominatore $P(\mathbf{X})$ della formula di Bayes si può omettere, perché
non dipende da $W$ e quindi non altera l'argmax. Il modello acustico
$P(\mathbf{X} \mid W)$ misura quanto i suoni osservati siano compatibili con
una data sequenza di parole, e storicamente si scompone a sua volta in due
parti. Un **dizionario di pronuncia** traduce $W$ in fonemi; ogni fonema,
considerato insieme al precedente e al successivo (il *trifone*), è modellato
da un *Hidden Markov Model* sinistra-destra con tre stati. Gli HMM dei trifoni,
messi in fila nell'ordine delle parole di $W$, formano un HMM composto. Detta
$Q = (q_1, \dots, q_T)$ una sequenza dei suoi stati e $q_0$ il suo stato
iniziale, si ha

$$
P(\mathbf{X} \mid W) = \sum_{Q} \prod_{t=1}^{T} P(q_t \mid q_{t-1})\, p(\mathbf{x}_t \mid q_t),
\qquad
p(\mathbf{x} \mid q = j) = \sum_{m=1}^{M} \pi_{jm}\,\mathcal{N}\!\big(\mathbf{x};\, \boldsymbol{\mu}_{jm},\, \boldsymbol{\Sigma}_{jm}\big),
$$

dove la densità di emissione di ogni stato è una mistura di $M$ gaussiane (GMM)
con covarianze $\boldsymbol{\Sigma}_{jm}$ diagonali. Gli stati dei trifoni sono
decine di migliaia, troppi per stimarli uno per uno: per questo si raggruppano
con alberi di decisione fonetici, e i loro parametri si stimano con l'algoritmo
EM di Baum-Welch.

In decodifica la somma su $Q$ diventa il massimo calcolato dall'algoritmo di
Viterbi, e il modello di linguaggio entra con un peso, cioè elevato a un
esponente, $P(W)^{\lambda}$, con $\lambda$ di solito fra $5$ e $15$. Il peso è
necessario perché il modello acustico moltiplica le densità di centinaia di
frame come se fossero indipendenti, mentre frame vicini si somigliano molto. Di
conseguenza i suoi punteggi sono fuori scala rispetto a quelli del modello di
linguaggio, e $\lambda$ li riequilibra. Il modello di linguaggio $P(W)$ assegna
una probabilità a priori alle frasi, con gli $n$-grammi o, oggi, con reti
neurali, e disambigua gli omofoni.

Dal 2012 le reti neurali profonde prendono il posto delle GMM nel modello
acustico {cite}`hinton2012deep`. Ad esempio, su un insieme di conversazioni
telefoniche usato come banco di prova (Switchboard, RT03S) e a parità di dati di
addestramento, circa trecento ore, il tasso di errore sulle parole scende dal
$27{,}4\%$ del sistema a GMM al $18{,}5\%$, un terzo in meno.

`````

Il giudizio sul suono spetta al **modello acustico** (*acoustic model*); il
giudizio sulla plausibilità della frase, valutata come testo italiano, spetta al
**modello di linguaggio** (*language model*).

Su questa divisione del lavoro il riconoscimento vocale si è basato per
trent'anni, dagli anni Ottanta al 2010 circa. Nei testi di quel periodo
l'approccio è indicato con la sigla **HMM-GMM**, formata dai nomi di due modelli
già incontrati, che qui lavorano in coppia.

Il primo, l'HMM («modello di Markov nascosto»), descrive una parola come una
sequenza di stati nascosti, cioè non osservabili direttamente. Ogni fonema ne ha
tre, il suo attacco, il suo centro e la sua coda, e il passaggio della voce
dall'uno all'altro resta invisibile.

Si osservano soltanto i *frame*, i brevi tratti di pochi centesimi di secondo in
cui il segnale viene suddiviso (ne comincia uno ogni dieci millisecondi), e a
partire dai frame si risale agli stati. Lo stesso modello
compare in
{doc}`POS tagging ed entità </NaturalLanguageProcessing/etichettare-sequenze>`:
lì gli stati nascosti erano le categorie grammaticali, e ciò che si osservava
erano le parole.

Il secondo, la GMM (mistura di gaussiane), descrive come sono fatti i frame che
ciascuno stato produce. Ogni frame è ridotto a un vettore di poche decine di
misure, e la «a» pronunciata da mille persone diverse non dà mai lo stesso
vettore: dà una nuvola di vettori vicini, fitta attorno a un centro e sempre più
rada man mano che ci si allontana da esso.

Una gaussiana è la curva che descrive una nuvola di questo tipo, e quando la
nuvola ha una forma irregolare se ne sommano parecchie. La mistura di gaussiane
è lo stesso strumento usato in
{doc}`Riduzione e clustering </MachineLearning/riduzione-clustering>` per
trovare gruppi nei dati; qui ogni stato dell'HMM ha la propria.

L'ultimo salto è l'approccio **end-to-end** ("da un capo all'altro"), in cui
una sola rete neurale impara direttamente il passaggio dall'audio al testo,
senza che nessuno debba separare a mano la parte acustica da quella linguistica.

Alcune tecniche hanno reso possibile addestrare l'intero sistema a partire da
coppie (audio, testo). Fra queste ci sono la CTC (*Connectionist Temporal
Classification* {cite}`graves2006connectionist`) e i modelli con attenzione, in
cui una parte della rete ascolta tutto l'audio e un'altra scrive il testo.
Mentre scrive, la seconda parte torna a guardare il punto dell'audio che le
serve, e questo meccanismo è l'attenzione. Dalla CTC è nato poi il trasduttore,
che aggiunge ciò che alla CTC manca: la memoria del testo già scritto. Della CTC
conserva invece l'avanzamento frame per frame, che permette di trascrivere
mentre si parla. La sezione
{doc}`I modelli di riconoscimento </SpeechRecognition/modelli-asr>` descrive
queste tecniche una per una.

L'esempio più noto di sistema end-to-end è Whisper di OpenAI (2022): un unico
modello che trascrive quasi cento lingue, italiano compreso, e traduce in
inglese il parlato delle altre. Whisper è stato addestrato su circa 680.000 ore
di audio multilingue, che corrispondono a quasi settantotto anni di parlato
ininterrotto, giorno e notte.

Alla base di Whisper c'è un Transformer, l'architettura del {doc}`capitolo sui
Transformer </Transformers/overview>`, organizzato in due metà: un *encoder*,
che ascolta l'audio e lo riassume, e un *decoder*, che a partire da quel
riassunto scrive il testo.

## La catena di montaggio, passo per passo

Dal microfono al testo il suono attraversa alcune tappe, che sono sempre le
stesse ({numref}`fig-asr-pipeline`). In inglese la catena nel suo insieme si
chiama *pipeline* del riconoscimento vocale.

Nei sistemi end-to-end di oggi il modello acustico e il modello di linguaggio
sono confluiti in un'unica rete, e dall'esterno non si distinguono più. I nomi
di tutte le tappe sono però rimasti in uso. La prima tappa, l'estrazione delle
feature, di solito resta invece un calcolo fisso, eseguito prima che il suono
entri nella rete.

```{figure} ../figures/asr-pipeline.svg
:name: fig-asr-pipeline
:alt: "Diagramma di flusso a cinque stadi: audio, estrazione delle feature, modello acustico, modello di linguaggio, testo."
:width: 90%

Le cinque tappe del riconoscimento vocale. Dall'onda sonora si ricavano poche
misure per ogni frammento (le feature), il modello acustico giudica a quali
suoni somigliano, il modello di linguaggio sceglie fra le frasi che quei suoni
consentono, e in fondo esce il testo.
```

La prima tappa riduce il suono all'essenziale e si chiama **estrazione delle
feature** (*feature* è l'inglese per «caratteristiche»): al posto dell'onda
grezza si conservano poche misure per ogni frammento di suono. È questo
passaggio a rendere trattabile tutto il resto della catena.

`````{tab} Elementare

Il segnale grezzo contiene troppi dettagli per lavorarci direttamente.
Allora lo si taglia in fettine di pochi centesimi di secondo, i frame, e per
ognuna si misura "quanta energia c'è a ciascuna altezza sonora". Il risultato
somiglia alle barrette colorate che ballano nelle app della musica, dove quelle
più a sinistra si alzano con i suoni gravi e quelle più a destra con gli acuti.
I frame si prendono in parte sovrapposti, così una consonante che cade a
cavallo di un taglio non va persa. La sequenza di queste istantanee sonore è lo
spettrogramma, costruito passo per passo in
{doc}`Dal suono alle feature </Audio/dal-suono-alle-feature>`, e [il modello
acustico ascolta questa sequenza al posto dell'onda]{.pt-matita}.

Un tempo il modello acustico riceveva lo spettrogramma ancora più compresso,
una dozzina di numeri per frame. Lavorava bene, infatti, solo con poche misure
che non si ripetessero fra loro, mentre le barrette vicine dello spettrogramma
salgono e scendono quasi insieme, cioè ripetono in buona parte la stessa
informazione. Oggi le reti neurali di solito ricevono lo spettrogramma così
com'è.

`````

`````{tab} Superiore

Il segnale continuo viene diviso in frame sovrapposti e trasformato nello
spettrogramma log-mel costruito in
{doc}`Dal suono alle feature </Audio/dal-suono-alle-feature>`: [questo
spettrogramma è la matrice $\mathbf{X}$ che entra nel modello
acustico]{.pt-matita}. I sistemi classici
applicavano un ultimo passaggio, la trasformata coseno discreta (DCT), che
decorrelava i coefficienti e riduceva ogni frame a una dozzina di MFCC
(*Mel-Frequency Cepstral Coefficients*), una quarantina se si aggiungono le
derivate prima e seconda. La decorrelazione serviva alle covarianze diagonali
delle GMM, adatte a coefficienti poco correlati fra loro; i sistemi neurali
end-to-end, Whisper compreso, non applicano più la DCT.

`````

## Dove lo incontriamo

Il riconoscimento vocale è ormai ovunque: negli assistenti vocali (Siri, Alexa,
Google Assistant) che aspettano un comando; nella sottotitolazione automatica
di YouTube e delle videochiamate, preziosa per l'accessibilità; nella dettatura
che trasforma la voce in documenti, dai referti medici ai messaggi scritti
mentre si guida. È anche la porta d'ingresso di quasi ogni sistema che
"capisce" il parlato, perché compie il primo e difficile passo dall'onda alla
parola. Una volta che la voce è diventata testo, tocca agli strumenti del
linguaggio naturale interpretarne il significato.

In questo passaggio, però, gli errori sono ancora quotidiani e sotto gli occhi
di tutti. I sottotitoli automatici che scrivono una parola al posto di
un'altra, o che riempiono di frasi inventate un tratto di video in cui nessuno
parla, sono la parte visibile di limiti precisi, che la sezione
{doc}`I modelli di riconoscimento </SpeechRecognition/modelli-asr>` descrive
uno per uno.

La sintesi vocale percorre la strada opposta, dal testo all'onda sonora, e
chiude così il cerchio fra ascoltare e parlare: la descrive la sezione
{doc}`La voce sintetica </SpeechRecognition/sintesi-vocale>`.
