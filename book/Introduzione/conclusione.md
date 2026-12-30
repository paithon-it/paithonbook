---
titolo_ricerca: "L'AI, la nuova elettricità: una tecnologia di uso generale"
descrizione: "Il capitolo conclusivo dell'introduzione: l'AI come tecnologia di
  uso generale, che cambia il modo in cui si risolvono problemi in tanti
  settori."
---
# Conclusione

Nella storia compare, di tanto in tanto, una tecnologia che non si limita a
risolvere un problema, ma cambia il modo in cui si risolvono tutti gli altri: è
accaduto con la macchina a vapore, con l'elettricità, con il computer e con
Internet. Gli economisti danno a queste invenzioni il nome di **tecnologie di
uso generale** (*general-purpose technologies*) {cite}`bresnahan1995general`.
Ciascuna si diffonde col tempo in molti settori, continua a migliorare
e rende possibili nuove invenzioni dove arriva. Molti collocano fra queste anche
l'intelligenza artificiale, e la formula più fortunata per dirlo è quella di
Andrew Ng:

> L'intelligenza artificiale è la nuova elettricità.

Ng, che insegna all'Università di Stanford, è autore di alcuni fra i corsi di
machine learning più seguiti al mondo. La sua frase è uno slogan, e funziona
perché elimina le sfumature.

Nell'intervento del 2017 da cui la formula è tratta, però, il ragionamento
completo è più preciso: «proprio come l'elettricità ha trasformato quasi tutto
cento anni fa, oggi faccio davvero fatica a pensare a un settore che l'AI non
trasformerà nei prossimi anni» {cite}`ng2017electricity`. Quella di Ng è una
previsione, non un bilancio, e come tale andrà verificata. Alcuni esempi
concreti di questa trasformazione, tuttavia, esistono già.

Il primo esempio riguarda l'elettricità vera e propria. I servizi online sono
ospitati nei **data center** (centri di elaborazione dati), capannoni pieni di
server accesi giorno e notte. I server producono calore, che va smaltito di
continuo, e per questo il raffreddamento incide molto sui consumi di energia.
Già nel 2016 DeepMind, il laboratorio di ricerca sull'intelligenza artificiale
di Google, aveva usato le proprie reti neurali per suggerire come regolare gli
impianti di raffreddamento dei data center dell'azienda, riducendone il consumo
di energia fino al 40% {cite}`evans2016deepmind`.

Quel 40%, però, riguarda soltanto il raffreddamento. Oltre ai server e al
raffreddamento, infatti, un centro alimenta le luci, e una parte
dell'energia si disperde negli impianti elettrici. Chi gestisce questi centri
misura il peso di tutti i consumi diversi da quelli dei server, detti
ausiliari, con il **PUE** (*power usage effectiveness*), cioè il rapporto fra
l'energia totale del centro e quella assorbita dai soli server. Se, per
esempio, i server consumano $100$ e tutto il resto $10$, il PUE vale $110/100$,
cioè $1{,}1$: i consumi ausiliari sono un decimo di quelli dei server.

L'annuncio di DeepMind contiene anche un secondo numero: sul totale dei consumi
ausiliari il calo dichiarato fu del 15%. Questo 15% non va riferito all'energia
totale del centro, che comprende anche quella dei server. Nel centro
dell'esempio, il 15% di $10$ è $1{,}5$: si risparmia $1{,}5$ su $110$, cioè
circa l’1,4%.

Il secondo esempio viene dalla medicina. Una rete neurale del gruppo dello
stesso Ng, addestrata su più di novantamila tracciati raccolti da oltre
cinquantamila pazienti, riconosce le aritmie cardiache, cioè le irregolarità
del battito, in un elettrocardiogramma a una sola derivazione (un solo segnale,
invece dei dodici dell'esame completo), registrato da un monitor portatile. Per
valutarla si usa il **punteggio F1** (*F1 score*), una misura fra $0$ e $1$ che
premia chi trova le aritmie senza dare troppi falsi allarmi: chi ne trova $8$
su $10$ ottiene $0{,}8$ se dà $2$ falsi allarmi, ma circa $0{,}67$ se ne dà
$6$. Su un insieme di prova di alcune centinaia di tracciati, la rete supera il
cardiologo medio: $0{,}837$ contro $0{,}780$ {cite}`hannun2019cardiologist`.

Per il confronto, un gruppo di cardiologi esamina prima i tracciati e ne
discute finché non si accorda su una risposta, che diventa la risposta giusta.
Gli stessi tracciati passano poi ad altri cardiologi, che li leggono da soli.
Il punteggio F1 di ciascuno di loro, come quello della rete, si calcola
confrontando le sue risposte con quelle del gruppo. Chi stabilisce la risposta
giusta e chi viene misurato devono essere persone diverse: altrimenti i
cardiologi verrebbero giudicati sulle proprie risposte, e il confronto non
direbbe niente. Se ne conclude che la rete riconosce le aritmie un po’ meglio
del cardiologo medio, almeno su tracciati di quel tipo.

Il terzo esempio è AlphaFold, anch'esso di DeepMind, che ha imparato a
prevedere la forma tridimensionale delle proteine {cite}`jumper2021highly`. Una
proteina è una catena di amminoacidi, e in laboratorio la loro sequenza si
legge con relativa facilità. La catena, però, si ripiega su se stessa fino ad
assumere una forma tridimensionale precisa, da cui dipende la funzione della
proteina, e quella forma non si ricava altrettanto facilmente. Prevederla
partendo dalla sequenza era un problema aperto da mezzo secolo: AlphaFold lo fa
con un calcolo.

Conoscere la forma di una proteina permette di comprendere il ruolo che svolge
nel corpo e di studiare le malattie che si ritiene siano causate da proteine
«mal ripiegate», come l'Alzheimer, il Parkinson e la fibrosi cistica.

Da elenchi come questo va invece escluso un esempio che vi compare sempre: i
robot chirurgici che assistono il medico in sala operatoria. La precisione
delle loro incisioni, infatti, non deriva dall'apprendimento. La macchina
elimina il tremore della mano e riduce il gesto in scala: a un
centimetro percorso dalla mano del chirurgo corrispondono pochi millimetri
percorsi dalla punta dello strumento, in un rapporto che il chirurgo stesso
sceglie. È il risultato della meccanica e del controllo, cioè di buona
ingegneria.

Distinguere ciò che una macchina ha imparato da ciò che è buona ingegneria
serve anche a difendersi da due reazioni opposte che questa tecnologia suscita:
l'entusiasmo che la crede capace di qualunque cosa e il timore che la immagina
fuori controllo. Entrambe nascono dal non sapere che cosa ci sia dentro la
macchina, e per questo [il rimedio è lo stesso: guardarci dentro]{.pt-matita}.

Guardarci dentro non significa elencare tutte le regole che un modello di
grandi dimensioni ha imparato: nessuno è in grado di farlo. Si può però
misurare in che cosa sbaglia e su quali casi. Se poi il modello riceve una
fotografia, si può coprirne un pezzo alla volta per scoprire quale pezzo gli fa
cambiare risposta. Lo studio di queste tecniche è una disciplina a sé, a cui è
dedicato il capitolo {doc}`Interpretabilità </Interpretabilita/overview>`.

Questo esame non dice che tutto vada bene, ma fa capire di che cosa
preoccuparsi. Alcuni problemi sono reali, ad esempio un modello che sbaglia più
spesso con alcuni gruppi di persone che con altri, e a quelli è dedicato il
{doc}`capitolo sull'AI responsabile </AIResponsabile/overview>`.

Il libro prosegue con gli strumenti: {doc}`Python </Python/overview>`, il
linguaggio in cui è scritto il codice, e la
{doc}`matematica </Matematica/overview>` che serve davvero. Chi sa già usare
frazioni, potenze e percentuali impara il resto strada facendo.

Poi si entra nel merito con il {doc}`machine
learning </MachineLearning/overview>`, cioè l'apprendimento dagli esempi, e con
le {doc}`reti neurali </RetiNeurali/overview>`, che oggi si usano per le
immagini, per il testo e per il suono. Il {doc}`reinforcement
learning </ReinforcementLearning/overview>` serve quando gli esempi giusti non
esistono e resta soltanto un punteggio; i
{doc}`Transformer </Transformers/overview>` sono le reti neurali su cui si
basano i modelli con cui oggi si conversa.

Riepiloghiamo intanto le idee di questa introduzione.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un algoritmo è una ricetta: una lista finita di istruzioni precise che
  portano a un risultato. Quello di Euclide, per il massimo comune divisore, è
  fra i più antichi che si conoscano e si scrive in quattro righe di Python.
- Per moltissimi compiti (riconoscere un gatto, tradurre una frase) nessuno sa
  scrivere una ricetta che funzioni nel mondo reale. In questi casi si
  raccolgono migliaia di esempi e si lascia che le regole emergano dai dati: è
  in questo senso che un programma *impara*. Ogni esempio può avere accanto la
  risposta, scritta da una persona (l’etichetta), oppure contenerla già, come
  la parola che in una frase viene dopo.
- Dentro il programma c'è, quasi sempre, un elenco di numeri, i parametri, e
  l'addestramento cambia soltanto quelli: il comportamento del programma
  cambia di conseguenza.
- Il machine learning consiste nel ricavare le regole dagli esempi, il deep
  learning nel farlo con reti a molti strati, il reinforcement learning
  nell'imparare dalle conseguenze delle proprie azioni, con un punteggio al
  posto delle risposte giuste. Anche quest'ultimo è un tipo di machine
  learning, e può usare le reti profonde oppure no. L'intelligenza artificiale
  è più generale di tutti e tre, perché comprende anche i programmi che
  ragionano su regole scritte a mano.
- Gran parte di questi metodi segue lo stesso schema: si sceglie un punteggio
  da far salire (o un errore da far scendere), cioè la funzione obiettivo, e si
  lascia che sia la macchina a scoprire come farlo. Siamo però noi a scrivere
  quel punteggio, e quasi mai coincide esattamente con ciò che volevamo: un
  aspirapolvere premiato per ogni briciola raccolta può rovesciare il cestino e
  raccogliere due volte le stesse briciole.
- Quando gli esempi giusti mancano si ricorre al reinforcement learning, che
  usa questo vocabolario: l’agente decide, l’ambiente risponde con una nuova
  situazione (lo stato) e con un punteggio (la ricompensa), e la policy è la
  regola con cui l’agente sceglie, cioè ciò che deve imparare. Un robot si
  allena quasi sempre dentro una simulazione, e trasferire nella realtà ciò che
  ha imparato lì resta un problema aperto.
- Non tutto si può calcolare: nessun programma sa dire, per ogni programma, se
  si fermerà (Turing), e in ogni sistema di regole elencabile, senza
  contraddizioni e abbastanza ricco da contenere l'aritmetica ci sono verità
  che le regole non dimostrano (Gödel). I programmi che imparano restano
  programmi, quindi nessun metodo generale sa dire che cosa farà ciascuno di
  loro. Un singolo modello, su ingressi di lunghezza limitata, si può
  controllare, ma il tempo di calcolo può crescere rapidamente con la
  dimensione del modello.
- La storia dell'AI non è stata una salita continua: fra il 1956 e oggi ci sono
  stati due inverni, periodi in cui le promesse non si avveravano e i fondi
  venivano tagliati. L'AI funziona adesso perché si sono riunite tre
  condizioni: i dati, la potenza di calcolo e gli algoritmi.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Quasi tutti i metodi che seguono rientrano nello stesso schema: il
  comportamento si parametrizza con $\theta$, la sua qualità si misura con

  $$
  J(\theta) = \mathbb{E}_{\xi \sim p_\theta}[U(\theta, \xi)]
  $$

  e si cerca
  $\theta^\star \in \arg\max_\theta J(\theta)$, cioè
  $\arg\min_\theta \mathcal{L}$ con $\mathcal{L} = -J$.
- Quel valore atteso non si può calcolare, perché si riferisce ai casi futuri,
  e al suo posto si ottimizza una stima. Nel caso supervisionato è la media su
  un campione già raccolto; nel reinforcement learning i dati li genera la
  policy, e la loro distribuzione $p_\theta$ cambia mentre la si addestra. Nel
  primo caso la distanza fra il valore atteso e la sua stima è la differenza
  fra *ottimizzare* e *imparare*, oggetto del {doc}`capitolo sul machine
  learning </MachineLearning/overview>`.
- Allo schema fanno eccezione le GAN, che sostituiscono la minimizzazione con
  l'equilibrio di un gioco fra due reti, e il k-NN, un metodo non parametrico:
  non ha parametri da stimare con l'addestramento, perché al loro posto
  conserva i dati, ma restano da scegliere alcuni valori, come il numero di
  vicini. Lo schema ha inoltre un difetto noto, il *reward hacking*: $J$ è il
  punteggio scritto da noi, non l'obiettivo vero.
- Nel reinforcement learning un agente nello stato $s_t$ sceglie l'azione $a_t$
  secondo una policy $\pi(a \mid s)$, riceve la ricompensa $r_{t+1}$ e
  massimizza il ritorno atteso, cioè la media della somma scontata delle
  ricompense, $\mathbb{E}_{\pi}[\sum_t \gamma^t r_{t+1}]$, che è finito se le
  ricompense sono limitate e $0 \le \gamma < 1$.
- L'algoritmo di Euclide, basato sull'identità
  $\mathrm{MCD}(a,b) = \mathrm{MCD}(b, a \bmod b)$, termina in
  $O(\log \min(a,b))$ passi, cioè in $O(n)$ passi su numeri di $n$ cifre. Il
  tempo totale è $O(n^2)$, perché ogni cifra di quoziente richiede un tempo
  $O(n)$ e le cifre dei quozienti sono in tutto $O(n)$.
- Quanto ai limiti del calcolabile, la macchina di Turing dà all'algoritmo una
  definizione precisa. $\mathrm{HALT}$ è indecidibile, e con esso, per il
  teorema di Rice, ogni proprietà semantica non banale dei programmi; ogni
  teoria coerente e ricorsivamente enumerabile che interpreti l'aritmetica è
  incompleta (Gödel). L'indecidibilità vale per ogni formalismo
  Turing-completo, quindi anche per i programmi che imparano, presi come
  classe: non esiste un verificatore generale. Un modello fissato, su ingressi
  di lunghezza limitata, si può invece controllare, ma il costo può crescere
  rapidamente (verificare una rete ReLU è un problema NP-completo).
```

`````

Le regole che emergono dagli esempi e il punteggio da far salire torneranno in
tutto il libro; per metterli in pratica serve un linguaggio di programmazione,
e si parte da Python.

Benvenuto in *Paithon Book*.
