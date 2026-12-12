---
titolo_ricerca: "Ricerca e pianificazione: l'albero dei futuri"
descrizione: "Come una macchina sceglie le mosse esplorando un albero di futuri:
  stati e mosse, l'esplosione combinatoria e le potature che la rendono
  gestibile."
---
# Ricerca e pianificazione: l’albero dei futuri

```{image} ../figures/aperture/ricerca.png
:class: pt-apertura only-light
:width: 100%
:alt: Un re degli scacchi su un pezzo di scacchiera, da cui sale un albero di linee tratteggiate che si ramifica nelle mosse possibili.
```

```{image} ../figures/aperture/ricerca-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un re degli scacchi su un pezzo di scacchiera, da cui sale un albero di linee tratteggiate che si ramifica nelle mosse possibili.
```

Una cassa piena di ingranaggi e di contatti elettrici gioca a scacchi da sola
davanti al pubblico, in una sala di Parigi, nel 1914. L’ha costruita due anni
prima l’ingegnere spagnolo Leonardo Torres Quevedo, e dentro non c’è nessuno.
In questo è diversa dal famoso Turco, l’automa che più di un secolo prima
aveva girato l’Europa con un giocatore in carne e ossa nascosto nel mobile. La
macchina di Torres Quevedo riconosce la posizione dei pezzi, muove i propri e
non ha bisogno di nessuno che le dica che cosa fare.

La macchina non gioca una partita intera, ma soltanto una sua fase, quella
conclusiva, che negli scacchi si chiama **finale**: da una parte il re e la
torre, dall’altra il solo re avversario. Gioca però questo finale contro
chiunque e da qualunque posizione, e arriva sempre allo scacco matto, cioè al
re avversario attaccato senza nessun modo di sottrarsi. Non sempre ci arriva in
fretta: impiega più mosse del necessario, a volte più di quante il regolamento
ne conceda. Dopo cinquanta mosse senza catture né mosse di pedone, infatti, si
può chiedere la patta, cioè il pareggio. La macchina ignora il regolamento, e
al matto arriva comunque.

Tutto questo avviene senza guardare avanti: la macchina non immagina le mosse
dell’avversario, non esamina varianti e non valuta niente. Legge dove si trovano
i tre pezzi e applica una regola fissa, scritta a mano dentro gli ingranaggi,
del tipo «se il re nemico sta in questa fascia, porta la torre una riga più in
là». Una regola del genere esiste perché il finale di re e torre contro re è un
problema abbastanza piccolo da ammettere una procedura risolutiva: qualcuno l’ha
trovata e l’ha scritta, e la macchina la esegue.

Per la partita intera una procedura del genere non esiste: nessuno sa scrivere
una regola che, data una posizione qualunque, dica quale mossa fare. Bisogna
allora immaginare il seguito, come fa un giocatore umano davanti alla
scacchiera: se muovo qui, lui risponde là, e allora io potrei…

Questo modo di immaginare, condotto con ordine, è una delle idee fondanti
dell’intelligenza artificiale, e prende il nome di **ricerca** (*search*). Un
programma di ricerca non ha un bersaglio né esempi da imitare, e non impara
niente: tutta la sua forza sta nel guardare avanti, esaminando le mosse
possibili prima di farle.

Quando ciò che si vuole dalla ricerca è una sequenza di mosse da eseguire poi
nell’ordine, la stessa attività prende il nome di **pianificazione**
(*planning*). I pianificatori in senso stretto descrivono il
problema in un linguaggio apposito, che elenca i fatti veri in ciascuno stato e,
per ogni azione, le condizioni che la rendono possibile e gli effetti che
produce. Il procedimento su cui si basano, però, è la stessa ricerca.

## Gli stati, le mosse, e l’albero che ne esce

Per condurre una ricerca servono pochi elementi, e sono gli stessi per gli
scacchi, per il navigatore satellitare e per il rompicapo di plastica in cui si
fanno scivolare delle tessere numerate dentro una cornice.

Il primo elemento è la descrizione della situazione in cui ci si trova, che si
chiama **stato**: negli scacchi è la posizione di tutti i pezzi sulla
scacchiera, per il navigatore l’incrocio raggiunto, nel rompicapo la
disposizione delle tessere. Servono poi le mosse ammesse in ciascuno stato,
insieme allo stato in cui porta ciascuna di esse. Infine bisogna saper
riconoscere lo stato di arrivo, cioè quello in cui il problema è risolto.

Da questi elementi nasce sempre lo stesso oggetto: dallo stato di partenza
escono tante linee quante sono le mosse possibili, e ciascuna porta a uno
stato; da ciascuno di questi escono a loro volta le linee delle mosse possibili
in quello stato, e così via. La figura che si ottiene è un albero, la stessa
forma degli {doc}`alberi decisionali </MachineLearning/alberi-ensemble>`, e
ogni suo punto è un nodo: uno stato, raggiunto per un cammino preciso.

Rispetto agli alberi della natura questo albero è capovolto: la radice sta in
cima, e in fondo, all’estremità di ogni ramo, ci sono le foglie, cioè i nodi da
cui non si può proseguire (negli scacchi, le posizioni in cui la partita è
finita). Ogni cammino dalla radice a una foglia rappresenta un futuro possibile.

`````{tab} Elementare

Prendi il rompicapo con le tessere numerate che scorrono in una cornice. Una
delle caselle è vuota, e per rimettere i numeri in ordine si fa scivolare nel
buco una tessera alla volta.

Lo stato è la disposizione che le tessere hanno in questo momento. Le mosse
possibili sono tante quante le tessere che confinano con la casella vuota: due,
tre o quattro, a seconda di dove si trova il buco. Ogni mossa si può scrivere
come una regola con un prima e un dopo: ad esempio, se il buco sta accanto al 7,
il 7 ci può scivolare dentro, e dopo la mossa il buco sta dove prima c’era il 7.
Lo stato di arrivo è quello con i numeri in ordine.

Adesso, senza toccare il rompicapo, disegna su un foglio le situazioni a cui
portano le mosse. Puoi farlo perché sai come staranno le tessere dopo una
mossa anche senza eseguirla, e lo sai per tutte le mosse che vuoi. In cima
metti la situazione di partenza.
Nella riga sotto va un riquadro per ciascuna mossa che puoi fare: supponiamo
che siano tre, e che restino tre in ogni situazione. La riga successiva ha
allora nove riquadri, quella dopo ventisette, la quarta ottantuno. Dopo quattro
righe hai disegnato centoventi riquadri e non sei ancora arrivato da nessuna
parte: in un rompicapo mescolato bene la soluzione sta una ventina di mosse più
in basso.

Molti di quei riquadri ripetono una disposizione delle tessere già disegnata
altrove. Se fai scivolare il 7 nel buco e poi lo rimetti dov’era, le tessere
tornano come stavano all’inizio. Sul foglio, però, la situazione di partenza e
quella dopo le due mosse sono due riquadri lontani fra loro, e sotto ciascuno
ricominci da capo a disegnare tutto quello che viene dopo.

Le situazioni diverse in cui il rompicapo può trovarsi sono tante, ma il loro
numero è fisso. Quello dei riquadri sul foglio non lo è, perché [ogni
situazione occupa un riquadro per ogni strada che porta fin lì]{.pt-matita}, e
di strade se ne possono inventare quante si vuole.

Quel disegno è l’albero, e non lo si costruisce mai per intero: se ne costruisce
un pezzetto, lo si guarda e si decide da che parte continuare.

`````

`````{tab} Superiore

**Definizione (problema di ricerca).** Un problema di ricerca è definito da
cinque componenti: lo spazio degli stati $\mathcal{S}$; lo stato iniziale
$s_0 \in \mathcal{S}$; l’insieme $\mathcal{A}(s)$ delle azioni ammesse in
ciascuno stato; una funzione di transizione $\mathrm{ris}(s, a)$, che
restituisce lo stato a cui porta un’azione eseguita in un dato stato; un test di
arrivo, che nei giochi prende il nome di test di terminazione. Se le azioni
hanno costi diversi si aggiunge la funzione $c(s, a, s')$, che assegna un costo
a ciascun passo. Una **soluzione** è una sequenza di azioni che porta da $s_0$ a
uno stato che supera il test; il suo costo è la somma dei costi dei passi, e
$C^*$ indica il costo minimo fra tutte le soluzioni.

Si noti che in questa definizione gli stati sono *atomici*: l’algoritmo li
genera e li confronta, ma non ne esamina la struttura interna. La pianificazione
in senso stretto li descrive invece in forma *fattorizzata*: uno stato è
l’insieme dei fatti che vi sono veri, e un’azione è caratterizzata da
**precondizioni** (i fatti che devono valere per poterla eseguire) e da
**effetti** (i fatti che aggiunge e quelli che toglie). Il linguaggio di
riferimento per questa descrizione si chiama PDDL. Dalla descrizione
fattorizzata il pianificatore ricava stime indipendenti dal dominio, ad esempio
contando i passi necessari a risolvere il problema quando si ignorano le
precondizioni {cite}`russell2020artificial`; la ricerca che usa queste stime,
però, resta la stessa.

Dalla definizione di problema discende l’**albero di ricerca** (*search tree*),
che non va confuso con lo spazio degli stati. Lo spazio degli stati è un grafo:
uno stesso stato si può raggiungere per cammini diversi, e la stessa posizione
può ripresentarsi (in questo caso si parla di trasposizione, approfondita nella
{doc}`sezione sui giochi </Ricerca/giocare-contro-qualcuno>`). L’albero di
ricerca è invece la struttura che l’algoritmo costruisce mentre esplora lo
spazio degli stati. Ciascun suo **nodo** contiene uno stato, il nodo da cui
proviene e il costo $g(n)$ del cammino che lo raggiunge. Due nodi diversi
possono quindi contenere lo stesso stato, [uno per ogni cammino che vi
arriva]{.pt-matita}, e se lo spazio degli stati contiene cicli l’albero è
infinito.

Già il grafo cresce in modo esponenziale con la dimensione del problema: il
rompicapo delle otto tessere, ad esempio, ha 181.440 stati raggiungibili, quello
delle quindici più di diecimila miliardi. L’albero di ricerca supera il grafo di
un fattore tanto maggiore quanto più numerosi sono i cammini che portano a uno
stesso stato.

Il costo della ricerca dipende da due grandezze. La prima è il **fattore di
ramificazione** $b$ (*branching factor*), cioè il numero medio di azioni ammesse
in uno stato. La seconda è la **profondità**, di cui si distinguono due valori:
$d$ è la profondità a cui si trova la soluzione, $m$ la profondità massima
dell’albero. Un albero completo fino a profondità $d$ ha circa $b^d$ nodi,
perché a ogni livello il numero dei nodi si moltiplica per il fattore di
ramificazione, invece di aumentare di una quantità fissa.

`````

## Perché l’albero esplode, e perché è il problema

Sono i numeri a stabilire se un problema è soltanto difficile o se non si può
affrontare affatto.

Negli scacchi, in una posizione tipica, le mosse legali sono circa
trentacinque, e una partita dura in media un’ottantina di mosse, contando quelle
di entrambi i giocatori {cite}`russell2020artificial`. L’albero completo di una
partita ha quindi un numero di nodi dell’ordine di trentacinque elevato a
ottanta.

Le cifre di questo numero si contano con due righe di codice. Per confronto si
contano anche quelle della stima del numero di atomi dell’universo osservabile,
che è attorno a un 1 seguito da ottanta zeri.

```python
albero = 35 ** 80   # trentacinque mosse a posizione, per ottanta mosse
atomi = 10 ** 80    # la stima degli atomi dell'universo osservabile
cifre_albero, cifre_atomi = len(str(albero)), len(str(atomi))
print(f"35^80 ha {cifre_albero} cifre e comincia con {str(albero)[0]}")
print(f"10^80 ne ha {cifre_atomi}: {cifre_albero - cifre_atomi} in meno")
```

```text
35^80 ha 124 cifre e comincia con 3
10^80 ne ha 81: 43 in meno
```

Un numero formato da un 3 seguito da altre centoventitré cifre non ha alcun
riscontro nel mondo fisico: anche se ogni atomo dell’universo fosse un computer
capace di esaminare una posizione al secondo, dal Big Bang a oggi l’albero degli
scacchi non sarebbe stato nemmeno sfiorato.

[Il problema diventa allora decidere bene esaminando soltanto una parte
piccolissima di quell’albero]{.pt-matita}, e le strade per riuscirci sono due.
La prima è cercare nel posto giusto, e per farlo serve una stima di quanto manca
alla fine, che si chiama euristica. La seconda è smettere di cercare dove non
serve: quando ci si accorge che un ramo è già peggiore di un altro che si
conosce, lo si abbandona senza esplorarlo oltre, e questa operazione si chiama
potatura.

```{figure} ../figures/albero-dei-futuri.svg
:name: fig-albero-futuri
:alt: "Un albero disegnato con pallini e linee, la radice in alto e i rami che scendono. A sinistra, una etichetta per ciascuna riga: «adesso» accanto al pallino solo in cima, «dopo una mossa» accanto ai tre della riga sotto, «dopo due mosse» accanto ai nove della riga seguente, «dopo tre mosse» accanto ai ventisette dell’ultima, che sono più piccoli e collegati con linee tratteggiate. Sotto, la scritta «e così via». A destra una colonna intestata «quanti sono» riporta 1, 3, 9, 27 e la nota «per tre a ogni riga»; in fondo, in terracotta, «dopo venti mosse» e «3.486.784.401», e sotto, smorzata, «dieci cifre, con tre mosse sole»."
:width: 92%

Anche con sole tre mosse per stato il numero a destra cresce molto in fretta: a
ogni riga non aumenta di tre, ma si moltiplica per tre, e dopo venti righe ha
dieci cifre. Con le trentacinque mosse degli scacchi e ottanta righe, le cifre
diventano centoventiquattro.
```

Il numero a destra nella {numref}`fig-albero-futuri` è il motivo per cui nessun
algoritmo di ricerca costruisce l’albero intero, salvo quando il gioco è
abbastanza piccolo da permetterlo, come nel caso del tris. In tutti gli altri
casi l’algoritmo sceglie quale parte dell’albero costruire.

## Che cosa si sa del mondo

Con la ricerca una macchina non si limita più a riconoscere quello che ha
davanti, ma decide che cosa fare. Ciò che può fare dipende da quanto sa del
mondo e da quanto il mondo è grande, e sono queste due condizioni a separare la
ricerca dal {doc}`reinforcement learning </ReinforcementLearning/overview>`,
l’apprendimento per rinforzo.

Quando il mondo è noto ed è piccolo, si sa dove porta ogni mossa e quale
ricompensa dà, e questa conoscenza prende il nome di *modello* del mondo. In
questo caso si possono passare in rassegna tutti gli stati e calcolare il valore
di ciascuno, cioè quanto ci si può aspettare di guadagnare da quello stato in
avanti giocando bene. Se il mondo è un labirinto, ad esempio, accanto a ogni
casella si annota quanto conviene trovarcisi. Questo metodo è la programmazione
dinamica, e il reinforcement learning comincia proprio da qui, nella sezione su
{doc}`MDP e funzioni valore </ReinforcementLearning/mdp-valore>`.

Se il mondo è noto ma enorme, gli stati sono più di quanti se ne possano passare
in rassegna. Allora si guarda in avanti a partire dallo stato in cui ci si
trova, lungo pochi rami scelti bene. Quando la ricerca arriva fino in fondo,
come nel rompicapo delle tessere, ne risulta il piano intero; quando non ci
arriva, come negli scacchi, ne risulta soltanto la mossa da fare subito, e alla
mossa successiva si ricomincia. È il campo della ricerca in avanti.

Resta il caso in cui il mondo non è noto: nessuno dice dove porta una mossa né
quale ricompensa dà, e quindi bisogna provare e osservare il risultato. È il
reinforcement learning senza modello, quello dei metodi Monte Carlo e delle
differenze temporali, che il capitolo sul reinforcement learning tratta dopo il
caso a modello noto.

## Dall’albero dei futuri alle sue potature

In questo capitolo si parte da un mondo senza avversari, in cui l’unica
difficoltà è la dimensione dello spazio da esplorare. Si comincia dalla ricerca
a tentoni, se ne misura il costo, e poi si introduce la novità che riduce di più
il lavoro: una stima di quanto manca alla fine. Da questa stima nasce A\* (si
legge «a stella»), un algoritmo del 1968, e si vede quale condizione precisa la
stima deve rispettare perché l’algoritmo non sbagli strada. A\* è ancora oggi
alla base della ricerca di percorsi, dai videogiochi ai navigatori, e in questi
ultimi lavora insieme a calcoli fatti in anticipo.

Poi, dall’altra parte del tavolo, si siede un avversario. Si incontrano allora
il modo di ragionare sui giochi a due, che si chiama minimax, e la potatura che
permette di ignorare interi rami senza esaminarli. Compare anche il difetto di
ogni ricerca che si ferma a una profondità fissa e lì deve giudicare la
posizione a occhio: è l’effetto orizzonte, cioè il disastro che si trova un
passo oltre l’ultima mossa esaminata. Segue un gioco di fiammiferi, il Nim, in
cui questo difetto non esiste, perché basta la posizione per stabilire chi
vince, senza guardare avanti.

Infine si rendono esplicite le ipotesi che la ricerca ha dato per scontate, e si
tolgono una alla volta: quando ne manca una si arriva a un metodo diverso, e
quando manca la più importante si arriva al reinforcement learning.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- La macchina di Torres Quevedo, che nel 1914 giocava a scacchi da sola, non
  pensava affatto: seguiva una regola scritta a mano, e poteva farlo perché il
  finale che giocava era un problema abbastanza piccolo da ammettere una regola
  del genere.
- Per i problemi che non hanno una regola del genere bisogna immaginare i
  futuri possibili: partendo dalla situazione attuale, che cosa succede se
  faccio questa mossa, e poi quella, e poi quell’altra. I futuri immaginati
  formano un albero, in cui la stessa situazione ricompare in tanti punti
  diversi, uno per ogni strada che porta fin lì.
- L’albero cresce in modo esplosivo: a ogni passo in più che si guarda avanti,
  il numero dei futuri non aumenta di poco, ma si moltiplica. Per gli scacchi
  si arriva a un numero di centoventiquattro cifre, quarantatré in più di
  quante ne servano per contare gli atomi dell’universo.
- Per questo l’albero, salvo nei giochi piccoli come il tris, non si costruisce
  mai per intero: se ne sceglie una parte da costruire, cercando nel posto
  giusto grazie a una stima di quanto manca (l’euristica) e smettendo di
  cercare dove non serve (la potatura).
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un problema di ricerca è definito da stati, stato iniziale, azioni, funzione
  di transizione e test di arrivo, a cui si aggiungono eventualmente i costi
  dei passi; una soluzione porta dallo stato iniziale a uno stato che supera il
  test, e $C^*$ è il costo minimo. Dal problema discende l’albero di ricerca,
  la struttura che l’algoritmo costruisce, in cui ogni nodo corrisponde a uno
  stato raggiunto per un cammino preciso. L’albero va distinto dal grafo dello
  spazio degli stati, che cresce già in modo esponenziale con la dimensione del
  problema: l’albero supera il grafo di un fattore tanto maggiore quanto più
  numerosi sono i cammini verso uno stesso stato.
- Il costo dipende da due grandezze, il fattore di ramificazione $b$ e la
  profondità: un albero completo fino a profondità $d$ ha $O(b^d)$ nodi. Per gli
  scacchi $b \approx 35$ e una partita dura in media ottanta mosse contando
  entrambi i giocatori {cite}`russell2020artificial`, quindi l’albero ha
  $35^{80} \approx 3 \cdot 10^{123}$ nodi, un numero di centoventiquattro
  cifre. La stima dipende dalla durata assunta: con cinquanta mosse per
  giocatore si arriva a $35^{100} \approx 10^{154}$.
- La ricerca è pianificazione a modello noto: si assume di poter interrogare la
  funzione di transizione quante volte si vuole, a costo nullo. Il
  {doc}`capitolo sul reinforcement learning </ReinforcementLearning/overview>`
  toglie proprio questa ipotesi.
- A differenza della programmazione dinamica, che calcola il valore di tutti gli
  stati, la ricerca guarda in avanti a partire dal solo stato corrente. Quando
  raggiunge uno stato che supera il test di arrivo, come nel rompicapo, ne
  risulta il piano intero; quando non lo raggiunge, come nei giochi, ne risulta
  soltanto la mossa da fare subito, e alla mossa successiva il lavoro ricomincia
  da capo.
```

`````

La sezione su come {doc}`esplorare lo spazio </Ricerca/esplorare-lo-spazio>`
comincia dal caso più semplice, la ricerca senza avversari.
