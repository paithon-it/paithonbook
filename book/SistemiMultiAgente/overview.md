---
titolo_ricerca: "Sistemi multi-agente: molti agenti che decidono"
descrizione: "Che cosa cambia quando le decisioni sono distribuite tra molti
  agenti: la regola che dà forma al collettivo, quando conviene e le tre domande
  del capitolo."
---
# Sistemi multi-agente: molti che decidono

```{image} ../figures/aperture/sistemi-multi-agente.png
:class: pt-apertura only-light
:width: 100%
:alt: Un grande stormo di storni disegna una forma fluida nel cielo, sopra i pini a ombrello e la sagoma di una cupola.
```

```{image} ../figures/aperture/sistemi-multi-agente-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un grande stormo di storni disegna una forma fluida nel cielo, sopra i pini a ombrello e la sagoma di una cupola.
```

Chi attraversa Roma in un pomeriggio d'inverno ha visto almeno una volta gli
stormi di storni. Poco prima del tramonto migliaia di uccelli arrivano dalla
campagna e, sopra gli alberi su cui si posano (il posatoio), disegnano forme
che si allungano, si piegano e tornano compatte. Per decenni quello spettacolo
ha suscitato stupore, ma non lo si è potuto misurare. Non si sapeva dire
*che cosa* guardi un singolo storno mentre vira, perché nessuno era riuscito a
seguire un uccello alla volta dentro una nuvola di migliaia.

Ci ha provato, fra il dicembre 2005 e il febbraio 2006, un gruppo di fisici dei
sistemi complessi (CNR-INFM, Sapienza, Istituto Superiore di Sanità),
all'interno del progetto europeo **StarFlag**. Andrea Cavagna guidava il lavoro
sul campo. Insieme a Irene Giardina progettò anche l'algoritmo con cui gli
uccelli vennero riconosciuti da un'immagine all'altra, e Massimiliano Viale ne
scrisse il codice. Fra i dodici autori che firmarono il risultato compaiono
anche Nicola Cabibbo e Giorgio Parisi, che nel 2021 avrebbe ricevuto metà del
Nobel per la fisica. La motivazione del premio era la scoperta di come il
disordine e le fluttuazioni, cioè le piccole variazioni casuali attorno al
valore medio, si intrecciano nei sistemi fisici, dalla scala atomica a quella
planetaria.

Il laboratorio era la terrazza di Palazzo Massimo, al Museo Nazionale Romano,
che si affaccia sugli alberi del posatoio, nella piazza davanti alla stazione
Termini. Lassù, trenta metri sopra la strada, i fisici montarono tre postazioni
fotografiche che scattavano tutte nello stesso istante. Due erano lontane
venticinque metri l'una dall'altra, la terza stava a soli due metri e mezzo da
una delle prime due. Volevano dieci fotogrammi al secondo, ma oltre i cinque le
loro macchine non riuscivano più a scattare insieme. Su ogni postazione misero
allora due macchine, sei in tutto, ciascuna a cinque scatti al secondo. Gli
scatti dell'una cadevano a metà fra quelli dell'altra, e così la coppia
raggiungeva la frequenza voluta.

Due fotografie scattate nello stesso istante da punti diversi bastano a
stabilire dove si trova un uccello nello spazio, con la stessa geometria con
cui due occhi ricavano la profondità. Prima, però, bisogna capire quale puntino
di una foto e quale puntino dell'altra siano lo stesso uccello, quando i
puntini sono migliaia e si somigliano tutti. Era questo il problema che fino ad
allora aveva reso lo spettacolo impossibile da misurare, e la terza postazione
serviva a risolverlo.

Fra le due postazioni lontane l'algoritmo riusciva ad abbinare un uccello su
cinque, troppo poco; fra due postazioni vicine, che vedono quasi la stessa
scena, ne abbinava nove su dieci. Due postazioni vicine, d'altra parte, sono
come due occhi quasi sovrapposti, e misurano la profondità con poca precisione:
per misurarla bene serve la coppia lontana. La terza postazione permette di
avere entrambe le cose. Gli abbinamenti si fanno fra le due vicine, dove sono
facili, e la geometria delle tre viste li trasferisce sulla coppia lontana.
Vennero così ricostruiti in tre dimensioni dieci stormi, ciascuno ripreso per
qualche secondo; il più numeroso arrivava a 2600 individui.

Il risultato fu pubblicato nel 2008 su *PNAS*, la rivista dell'Accademia delle
scienze statunitense {cite}`ballerini2008interaction`, e cambiò il modo di
porre il problema. Quasi tutti i modelli che descrivevano gli stormi davano
per scontato che ogni uccello reagisse ai compagni che si trovano entro un
certo raggio, ad esempio due metri: chi sta dentro il raggio conta, chi sta
fuori no. Una regola di questo tipo si dice **metrica**, perché è espressa da
una distanza in metri. Anche i modelli che contavano i vicini, invece di
misurarne la distanza, continuavano a dare più peso ai compagni vicini e meno
a quelli lontani, e così la distanza in metri rientrava nella regola.

I dati di Roma mostrano una regola diversa. [Ogni storno interagisce con un
numero pressoché fisso di vicini, sei o sette]{.pt-matita} (la media sui dieci
stormi è sei e mezzo), a qualunque distanza si trovino. Lo si vede confrontando
gli stormi fra loro. Entro uno stesso raggio, il più fitto dei dieci contiene
dieci volte tanti uccelli quanti ne contiene il più rado. Se la regola fosse
metrica, nello stormo più fitto ogni storno avrebbe dieci volte tanti compagni
con cui interagire; invece ne ha sei o sette nell'uno e nell'altro. La distanza
che governa lo stormo è quindi **topologica**. Qui la parola vuol dire soltanto
che conta il numero d'ordine del vicino (il primo, il secondo, fino al settimo
più vicino) e non la distanza in metri che lo separa dallo storno.

Vent'anni prima Craig Reynolds aveva mostrato che tre regole locali (stare
distanti, allinearsi, restare uniti) bastavano a far volare uno stormo
credibile in computer grafica. Reynolds chiamò i suoi uccelli simulati
**boids** {cite}`reynolds1987flocks`, da *bird-oid*, «simile a un uccello». Le
sue erano regole metriche, mentre in natura, come mostrano i dati di Roma, gli
storni ne seguono una diversa. Fra poco al posto degli uccelli ci saranno
programmi che si scambiano messaggi, e la domanda resterà la stessa: quanto del
comportamento di un gruppo dipende dal modo in cui ciascuno guarda gli altri.

## Il collettivo è nella regola

Finché la densità dello stormo resta la stessa, la regola metrica e la regola
topologica prevedono lo stesso comportamento, e nessuna osservazione
permetterebbe di distinguerle. Le loro previsioni divergono quando la densità
cambia, per esempio quando lo stormo si dirada per sfuggire a un falco, nel
momento in cui restare uniti è più importante. La
{numref}`fig-regola-metrica-topologica` applica le due regole allo stesso
stormo, una accanto all'altra.

```{figure} ../figures/regola-metrica-e-topologica.svg
:name: fig-regola-metrica-topologica
:alt: "Quattro riquadri, due colonne per due righe, con lo stesso stormo di novanta uccelli disegnato su un piano. In alto lo stormo è fitto, in basso lo stesso stormo diradato fino a occupare una superficie doppia, disegnato con lo stesso metro. La colonna di sinistra applica la regola metrica: un cerchio pieno di raggio fisso attorno all'uccello in ocra al centro, con un segmento verso ogni compagno che ci sta dentro. Da fitto i compagni collegati sono 7, da rado sono 3: il cerchio è lo stesso e dentro ne restano meno della metà. La colonna di destra applica la regola topologica: un cerchio tratteggiato che arriva fino al settimo compagno più vicino. Da fitto i compagni collegati sono 7, da rado sono ancora 7, e sono gli stessi uccelli: a cambiare è solo il raggio del cerchio, che si allarga del 41 per cento."
:width: 88%

Lo stesso stormo, disegnato su un piano per poterlo osservare, prima fitto e
poi diradato fino a occupare una superficie doppia. Con la regola metrica il
raggio resta lo stesso, e al suo interno rimangono tre compagni invece di
sette. Con la regola topologica i sette compagni più vicini sono ancora quei
sette, e cambia soltanto la distanza del settimo, che qui aumenta del 41 per
cento. Nell'aria, dove lo stormo si muove, questa distanza aumenta meno, perché
c'è una dimensione in più su cui distribuirsi.
```

`````{tab} Elementare

Lo stormo si dirada fino a occupare uno spazio doppio, con lo stesso numero di
uccelli. Con la regola metrica ogni storno guarda dentro una sfera con un
raggio di due metri, e la sfera si svuota un po’ di più ogni volta che lo
stormo si allarga. I sette compagni di prima diventano tre o quattro, poi
ancora meno, finché ogni storno resta solo nel momento peggiore. Con la regola
topologica, quella dei sette vicini, i compagni sono sempre sette, e resta
soltanto da capire di quanto si siano allontanati.

Si sono allontanati meno di quanto si potrebbe pensare. Per calcolarlo usiamo
una scatola a forma di cubo al posto della sfera: il calcolo è più semplice, e
lo sguardo va allargato nella stessa proporzione. Una scatola larga due metri,
lunga due e alta due contiene otto metri cubi. Per contenerne il doppio,
sedici, non serve una scatola con il lato doppio: quella ne conterrebbe
sessantaquattro, cioè otto volte tanto, perché allungando il lato la scatola
cresce in tutte e tre le direzioni insieme.

Proviamo allora ad allungare il lato di poco, da due metri a due e mezzo, un
quarto in più. Due e mezzo per due e mezzo per due e mezzo fa quindici metri
cubi e sei decimi, molto vicino ai sedici che cercavamo. Ecco perché a uno
storno, per ritrovare i suoi sette compagni in uno spazio doppio, basta
allargare lo sguardo di un quarto: lo spazio cresce molto più in fretta della
distanza.

Lo stormo resta unito perché la regola non riguarda i metri ma il numero dei
compagni, e quel numero resta lo stesso anche quando il gruppo si allarga.

`````

`````{tab} Superiore

Sia $\rho$ la densità locale, misurata in uccelli per unità di volume (nel
capitolo questa lettera avrà altri due significati, la correlazione fra votanti
e l'evaporazione del feromone, ciascuno secondo la convenzione del proprio
campo). Con una regola metrica di raggio $r$, il numero di vicini con cui un
individuo interagisce è $n(r) = \tfrac{4}{3}\pi r^{3} \rho$, proporzionale a
$\rho$. Questo numero è il grado di interazione dell'individuo, e crolla
quando lo stormo si dirada. Con una regola topologica si fissa invece il numero
di vicini $n_c$, e a variare è il raggio implicito,

$$
r_c \simeq \left(\frac{3\,n_c}{4\pi\rho}\right)^{1/3} \propto \rho^{-1/3},
$$

che dipende dalla densità solo come l'inverso della sua radice cubica:
dimezzare $\rho$ allunga $r_c$ di un fattore $2^{1/3} \approx 1{,}26$, cioè
del 26%. Il grado resta costante per costruzione,
e questa invarianza sostiene la coesione dello stormo anche in presenza di
grandi variazioni di densità. Gli autori argomentano questa tesi e la mostrano
su un modello a particelle auto-propulse in due dimensioni, ma non la
dimostrano. Le due formule valgono in un intorno abbastanza omogeneo e lontano
dal bordo dello stormo. Al bordo il conteggio dei vicini va corretto, e senza
correzione dà risultati sbagliati.

La verifica empirica sfrutta questa differenza. I dieci stormi hanno
rarefazioni molto diverse: la distanza media dal primo vicino, $r_1$, va da
$0{,}68$ a $1{,}51$ m. Al crescere di $r_1$ il raggio di interazione $r_c$
cresce in modo netto ($R^2 = 0{,}78$), mentre il numero di vicini interagenti
non mostra alcuna correlazione con la rarefazione. Con un raggio fisso,
$n_c^{-1/3}$ crescerebbe in proporzione a $r_1$; i dati danno invece $R^2 =
0{,}00021$. Il raggio segue quindi la densità e il grado no: in media $n_c =
6{,}5 \pm 0{,}9$ (errore standard) {cite}`ballerini2008interaction`.

Nel linguaggio dei grafi, quello dei {doc}`dati a grafo
</GraphNeuralNetwork/dati-a-grafo>`, la regola metrica costruisce un grafo a
raggio fisso. La regola topologica costruisce invece il grafo diretto degli
$n_c$ vicini più prossimi, in cui ogni nodo sceglie i propri $n_c$ archi
uscenti. In questo grafo il grado uscente è costante per costruzione. Il grado
entrante non lo è, perché la scelta non è necessariamente ricambiata e
l'interazione fra storni non è simmetrica: uno storno può guardarne un altro
senza che questo debba guardare lui. Il grafo, inoltre, non cambia affatto se
tutte le distanze vengono riscalate dello stesso fattore.

`````

Da questo confronto fra le due regole viene una tesi che vale ben oltre gli
uccelli: [a parità di individui, è la regola di interazione a determinare il
comportamento di un gruppo]{.pt-matita}. Lo si vede nelle simulazioni con cui
Ballerini e colleghi accompagnano le misure. Gli individui simulati sono sempre
gli stessi, e cambia soltanto la regola con cui ciascuno guarda i vicini. Con
la regola topologica lo stormo attaccato da un predatore, nell'esito più
probabile, resta intero; con la regola metrica, di norma, si spezza in più
tronconi. La bravura dei singoli conta ancora, ma non basta a prevedere il
comportamento del gruppo.

Ogni sezione che segue riprende questa tesi, con i programmi al posto degli
uccelli. In questo contesto un agente è un programma a cui si affida un
compito, e che lo porta avanti decidendo un passo alla volta che cosa fare.
Come gli stessi uccelli formano stormi diversi con regole diverse, così gli
stessi dieci agenti formano sistemi diversi a seconda di chi può scrivere a
chi.

## Perché adesso

Lo studio dei sistemi multi-agente non è nuovo. Gli agenti sono un filone
dell'intelligenza artificiale dagli anni Settanta, e l'intelligenza artificiale
*distribuita* ha studiato per trent'anni come far cooperare programmi separati:
in quale lingua comunicano, come si accordano su chi fa che cosa, come decidono
quando le loro risposte non coincidono. Sono le stesse domande dei sistemi
multi-agente, e in quei trent'anni hanno ricevuto risposte che conviene non
riscoprire male.

Rispetto ad allora è cambiato il costo di partenza, cioè quanto costa mettere
insieme una squadra di agenti. Un modello di linguaggio è un programma che,
dato un testo, ne scrive il seguito, e lo fa abbastanza bene da poter ricevere
le istruzioni a parole invece che in codice. Per definirne dieci copie basta
una riga di configurazione, perché il programma è sempre lo stesso. A
distinguere una copia dall'altra è soltanto il foglio di istruzioni che
ciascuna riceve prima di cominciare, il suo *system prompt*: «tu scrivi codice
e non discuti le scelte altrui», «tu cerchi errori e non ne proponi la
correzione». Con dieci fogli di istruzioni diversi la squadra è pronta.

Il costo vero comincia quando la squadra lavora, perché ogni messaggio che un
agente scrive è una chiamata al modello, e anche ogni messaggio che legge ha un
costo.

Del costo di una squadra e della forma da darle si parlerà a lungo, e per farlo
serve un esempio concreto: un costo non dice niente finché non si sa a quale
compito si riferisce. Prendiamo questa richiesta: «apri questo file di vendite
e dimmi quali negozi stanno peggiorando».

La richiesta arriva a una squadra di agenti, ciascuno con il proprio ruolo. Il
**coordinatore** la riceve e dirige il lavoro degli altri. Il
**programmatore** scrive il codice che apre il file e svolge l'analisi. Il
**revisore** legge il codice e ne giudica un solo aspetto: se è sicuro
eseguirlo, cioè se non cancella niente e non provoca danni. A quel punto tocca
di nuovo al coordinatore, perché è l'unico dei tre che può agire sul computer:
gli altri due scrivono e leggono testo, lui esegue il codice. Il risultato
dell'esecuzione torna al programmatore, che lo interpreta, e infine il
coordinatore consegna la risposta a chi aveva fatto la richiesta.

Questa squadra viene dall'articolo che presenta AutoGen
{cite}`wu2024autogen`, un framework, cioè una libreria di programmi pronti, con
cui conversazioni di questo genere fra agenti si scrivono in poche righe.
Nell'articolo i tre agenti si chiamano Commander, Writer e Safeguard, e
interrogano un modello che ottimizza le consegne di una catena di fornitura
(l'applicazione si chiama OptiGuide). Qui la domanda è diversa, ma i tre ruoli
sono gli stessi. Ogni volta che si parla di agenti che si scambiano messaggi,
la squadra a cui pensare è questa.

La {doc}`sezione sulle architetture degli agenti
</Agenti/architetture-e-valutazione>` ha già descritto ruoli come questi, uno
per uno: il pianificatore, l'esecutore che svolge il lavoro e il critico che lo
controlla. In questa squadra il programmatore è l'esecutore e il revisore è il
critico; il coordinatore pianifica e, in più, è l'unico che esegue il codice
sul computer. Qui si studia che cosa succede quando i tre lavorano insieme.

Definire i partecipanti è facile. Le difficoltà vengono dopo: stabilire chi
parla con chi, stabilire chi decide quando le proposte sono in disaccordo e
capire come ci si accorge che il gruppo nel suo insieme ha sbagliato.
Quest'ultima è una domanda che con un agente solo non si pone.

È anche la domanda meno ovvia. Quando sbaglia un gruppo, ogni sua parte presa
da sola sembra corretta: ciascun agente ha svolto il proprio turno, i messaggi
sono ben scritti, eppure il risultato è sbagliato. Vediamo due esempi. Nel
primo la richiesta di partenza si deforma passando da un agente all'altro, e
l'ultimo risponde benissimo a una domanda diversa da quella iniziale: è la
*deriva del compito*. Nel secondo un agente afferma con sicurezza qualcosa di
falso e nessuno lo controlla: è la *verifica assente o sbagliata*, uno dei modi
di fallire più frequenti.

In entrambi i casi [il difetto sta nella conversazione, non nei singoli
turni]{.pt-matita}. Catalogare le forme di questo difetto è un lavoro
cominciato da poco {cite}`cemri2025why`. La {doc}`sezione sul costo del
coordinamento </SistemiMultiAgente/costo-del-coordinamento>` riprende quel
catalogo, in cui i modi di fallire sono quattordici, raggruppati in famiglie,
e nessuno di questi due appartiene alla famiglia più numerosa.

## Molti battono uno solo se sbagliano in modo diverso

Prima di progettare una squadra bisogna chiarire quale ipotesi è implicita
nell'idea che «più teste ragionino meglio di una». L'idea non è sempre vera.
Perché lo sia serve anzitutto una condizione precisa: le teste devono
sbagliare in modo diverso l'una dall'altra. È anche una condizione facilissima
da violare quando gli agenti sono costruiti tutti allo stesso modo.

`````{tab} Elementare

Tre colleghi devono rispondere sì o no a una domanda difficile, e ognuno, da
solo, dà la risposta giusta sette volte su dieci. Se decidono a maggioranza, il
gruppo dà la risposta giusta quasi otto volte su dieci (78%), e con nove
colleghi arriva al 90%. Il gruppo fa meglio del singolo perché, per farlo
sbagliare, un errore solo non basta: devono sbagliare insieme più colleghi (due
su tre, cinque su nove), e questo succede più di rado. Quel 78 si ricava con
carta e matita, elencando i casi uno per uno, come fa la {doc}`sezione sui
protocolli e il consenso <protocolli-e-consenso>`; il 90 si ottiene allo stesso
modo, con molti più casi da elencare.

Il calcolo però vale solo se i tre sbagliano in modo *diverso*. Se hanno
studiato sugli stessi appunti sbagliati, sbagliano insieme: [la maggioranza
conferma l'errore invece di correggerlo]{.pt-matita}, e il gruppo dà la
risposta giusta sette volte su dieci, come ciascuno di loro. Si pagano tre
stipendi per avere il risultato di uno. Se invece i colleghi sbagliano di nuovo
in modo diverso, ma ciascuno dà la risposta giusta solo quattro volte su dieci,
votare *peggiora* le cose: tre colleghi arrivano al 35%, nove al 27%. Il voto
amplifica la tendenza di fondo, qualunque sia. Anche questi due numeri si
ricavano dallo stesso elenco di casi, rifatto partendo da quattro volte su
dieci invece che da sette.

`````

`````{tab} Superiore

Il **teorema della giuria di Condorcet** (1785) dà a questa idea una forma
precisa. Consideriamo $n$ votanti indipendenti che scelgono fra due
alternative, ciascuno dei quali sceglie quella corretta con la stessa
probabilità $p$, e supponiamo che la decisione sia presa a maggioranza
semplice. Con $n$ dispari, in modo che non si possa verificare un pareggio, la
probabilità che il gruppo abbia ragione è

$$
P_n = \sum_{k=\lfloor n/2 \rfloor + 1}^{n} \binom{n}{k}\, p^{k} (1-p)^{\,n-k},
$$

dove $\binom{n}{k}$ conta i modi in cui $k$ votanti su $n$ possono scegliere
l'alternativa corretta. Al crescere di $n$, $P_n \to 1$ se $p > 1/2$ e
$P_n \to 0$ se $p < 1/2$. Ad esempio, con $p = 0{,}7$ si ha $P_3 = 0{,}784$ e
$P_9 = 0{,}901$, mentre con $p = 0{,}4$ si ha $P_3 = 0{,}352$. La
disuguaglianza di Hoeffding fornisce la velocità di questa convergenza: detto
$S_n$ il numero di voti corretti, per $p > 1/2$ si ha

$$
P_n \;=\; \Pr\!\big(S_n > n/2\big) \;\ge\; 1 - e^{-2n\,(p - 1/2)^2},
$$

cioè l'errore del gruppo decade esponenzialmente in $n$. Il limite inferiore è
poco stringente ($p = 0{,}7$ e $n = 9$ danno soltanto $P_9 \ge 0{,}513$, contro
il valore esatto $0{,}901$), ma la sua forma è quella corretta. Il risultato
poggia su tre ipotesi: i voti sono indipendenti, la probabilità $p$ è la stessa
per tutti e il voto è sincero, cioè ciascuno vota per l'alternativa che ritiene
giusta. La derivazione, il caso a più alternative e un modello di errori
correlati si trovano nella {doc}`sezione sui protocolli e il consenso
<protocolli-e-consenso>`.

Fra queste ipotesi quella critica è l’**indipendenza degli errori**, che è
anche la più fragile quando gli agenti condividono il modello di base, i dati
di pre-addestramento e spesso metà del prompt. Nel caso limite di correlazione
perfetta si ha $P_n = p$ per ogni $n$: [la maggioranza di $n$ agenti vale un
agente]{.pt-matita}, ma ne moltiplica il costo. È la stessa conclusione dei
{doc}`metodi ensemble </MachineLearning/alberi-ensemble>`, in cui il guadagno
non viene dal numero di modelli ma dalla loro decorrelazione. La diversità
viene quindi prima della quantità. La stessa sezione sui protocolli e il
consenso elenca i modi di ottenerla, ciascuno con i suoi svantaggi.

`````

## Dal singolo agente al gioco: i prerequisiti

I sistemi multi-agente uniscono due idee, gli agenti autonomi e il
*reinforcement learning*, e ne anticipano una terza. Dagli agenti autonomi
prendono il ciclo osserva-ragiona-agisci e i ruoli specializzati: qui diamo per
acquisito il singolo agente e studiamo ciò che nasce quando gli agenti sono
molti.

Dal *reinforcement learning* ereditano il processo decisionale di Markov (MDP),
in cui si osserva uno stato, si sceglie un'azione, si riceve una ricompensa e
si passa allo stato successivo. Dallo stesso campo vengono la *policy* $\pi$,
cioè la regola con cui l'agente sceglie l'azione in ciascuno stato, e il
problema dell'assegnazione del merito (*credit assignment*). Il problema nasce
perché la ricompensa arriva alla fine di una partita, e bisogna stabilire
quale azione l'abbia meritata. Con più agenti la domanda si sdoppia: oltre a
*quale azione* ha prodotto il risultato, occorre stabilire *quale agente*.

La terza idea è quella delle {doc}`GAN </GAN/overview>`, che sono l'esempio
più puro di due parti che si spingono a vicenda a migliorare.

`````{tab} Elementare

Le GAN sono due reti che si allenano l'una contro l'altra: una produce immagini
false, l'altra cerca di smascherarle. Qui interessa soltanto come finisce la
loro partita. Di solito addestrare un programma somiglia a cercare il punto più
basso di una valle nella nebbia: si scende, e quando non si riesce più a
scendere si è arrivati. Con le GAN non è così, perché ogni passo avanti di una
rete rende più difficile il compito dell'altra, e non c'è una sola valle in
cui scendere. Si può sperare invece in un **equilibrio**, cioè nella
situazione in cui a nessuna delle due conviene più cambiare strategia finché
l'altra mantiene la sua, perché cambiando non guadagnerebbe niente. Un
equilibrio non è per forza un buon risultato: può essere la situazione in cui
tutti stanno peggio di come starebbero se si fidassero gli uni degli altri, e
in cui nessuno ci guadagna a muoversi per primo.

Un sistema multi-agente allarga questa partita: i giocatori possono essere
dieci, e non sono per forza avversari. Imparare diventa anche più difficile:
un agente solo studia in un mondo fermo, mentre dieci agenti studiano in un
mondo che si muove. [Il «mondo» di ciascuno contiene infatti gli altri nove,
che stanno imparando anche loro]{.pt-matita}. È come allenarsi per una gara in
cui anche gli avversari si allenano: la preparazione che il mese scorso bastava
per vincere non basterà più il mese prossimo.

`````

`````{tab} Superiore

Il quadro formale generalizza l'MDP a un **gioco stocastico**
(*stochastic game*). Qui, come nel *reinforcement learning*, $\pi$ indica la
policy, e non ha niente a che vedere con il $3{,}14$ della circonferenza. Un
gioco stocastico è la tupla
$(N, \mathcal{S}, \{\mathcal{A}^i\}, P, \{r^i\}, \gamma)$, formata da $N$
agenti, uno spazio di stati $\mathcal{S}$, gli spazi di azione
$\mathcal{A}^1, \dots, \mathcal{A}^N$, una transizione $P(s' \mid s, a)$ che
dipende dall'azione **congiunta** $a = (a^1, \dots, a^N)$, una ricompensa $r^i$
per ciascun agente e un fattore di sconto $\gamma \in [0, 1)$.

Se ogni agente osserva soltanto una parte $o^i$ dello stato e la ricompensa è
comune, il modello diventa il Dec-POMDP (processo decisionale di Markov
decentralizzato e parzialmente osservabile) {cite}`oliehoek2016concise`. È il
modello della sezione su {doc}`imparare insieme <imparare-insieme>`, e descrive
bene gli agenti linguistici, ciascuno dei quali vede soltanto il proprio
contesto.

Se $r^i = r$ per ogni $i$ il gioco è cooperativo. Se invece $N = 2$ e
$r^1 + r^2 = 0$ si ricade nel caso a somma zero, che è la forma minimax della
GAN. Con la *loss* non-saturante che si usa in pratica la somma non è più zero,
e la {doc}`sezione su come funziona una GAN </GAN/come-funziona>` spiega
perché. In un gioco l'obiettivo non è un minimo di $\mathcal{L}$ ma un
**equilibrio di Nash**, cioè un profilo di policy da cui nessun agente ha
interesse a deviare da solo. Formalmente, è un profilo $(\pi^1, \dots, \pi^N)$
tale che, per ogni agente $i$, ogni policy alternativa $\tilde{\pi}^i$ e ogni
stato $s$, valga
$V^i_{(\pi^i,\pi^{-i})}(s) \ge V^i_{(\tilde{\pi}^i,\pi^{-i})}(s)$. Qui $V^i$ è
il ritorno atteso di $i$, scontato con $\gamma$, e $\pi^{-i}$ indica le policy
degli altri agenti.

Con stati e azioni finiti e ritorno scontato, un equilibrio in policy
stazionarie esiste (per la somma zero {cite}`shapley1953stochastic`, in
generale {cite}`fink1964equilibrium`). Le policy di equilibrio, però, sono in
generale stocastiche. Ad esempio, nell'unico equilibrio di sasso, carta e
forbici ciascun giocatore sceglie ogni mossa un terzo delle volte. Con un
agente solo, invece, esiste sempre una policy ottima deterministica.

Di solito, inoltre, l'equilibrio non è unico: nel caso cooperativo il profilo
ottimo è un equilibrio, ma accanto a esso possono esisterne di peggiori, e
scegliere fra loro è un problema a sé.

Un equilibrio, poi, non è per forza un buon esito, come mostra il
**dilemma del prigioniero**. Le ricompense sono $(3,3)$ se cooperano entrambi,
$(5,0)$ o $(0,5)$ se defeziona uno solo e $(1,1)$ se defezionano entrambi.
Defezionare è la miglior risposta a qualunque mossa dell'altro, quindi l'unico
equilibrio è $(1,1)$. Questo è anche l'unico esito non **Pareto-ottimo**, cioè
l'unico che si può migliorare per qualcuno senza peggiorarlo per nessuno.

Ne segue che [il caso multi-agente non è quello singolo ripetuto $N$
volte]{.pt-matita}. Per l'agente $i$ l'ambiente comprende le policy $\pi^{-i}$
degli altri, che cambiano durante l'addestramento. Il processo che $i$ osserva
non è quindi stazionario, e le garanzie di convergenza del Q-learning, che
presuppongono un MDP fisso, non valgono più. La stessa sezione su imparare
insieme affronta questo problema.

`````

## Tre domande

In questo capitolo rispondiamo a tre domande, in quest'ordine. Conviene davvero
usare più di un agente, e a quale costo? Come si organizzano più agenti, cioè
chi parla con chi, con quali messaggi e con quale regola di decisione? Infine,
gli agenti possono imparare a coordinarsi, invece di essere programmati per
farlo? Agli storni, del resto, nessuno ha insegnato la regola dei sei o sette
vicini.

- La prima domanda riguarda il costo del coordinamento: si tratta di stabilire
  con i numeri quando più agenti battono un singolo agente ben progettato. I
  numeri sono quante volte si interroga il modello, quanto testo gli si fa
  rileggere e quante iterazioni di conversazione servono.
- La seconda domanda ha due parti. Una, chi parla con chi, riguarda le forme
  che può assumere lo schema delle comunicazioni (un coordinatore con i suoi
  lavoratori, la catena, la gerarchia, la lavagna condivisa, il mercato). Di
  ciascuna forma si guarda quanti passaggi richiede, quanto lavoro dà
  all'agente più carico e che cosa continua a funzionare se quell'agente si
  ferma. L'altra parte riguarda protocolli e consenso: i messaggi che
  dichiarano la propria funzione (una richiesta, un impegno, un rifiuto) e le
  regole per decidere (il voto di maggioranza, il dibattito), fino al caso più
  difficile, in cui un partecipante si guasta o mente.
- La terza domanda riguarda l'imparare insieme: il *reinforcement learning*
  multi-agente, il metodo in cui gli agenti si allenano vedendo tutto e poi
  giocano vedendo ciascuno solo la propria parte (l'addestramento centralizzato
  con esecuzione decentralizzata) e il *self-play* incontrato con AlphaGo.
- Oltre agli agenti linguistici ci sono poi sciami e simulazioni: regole locali
  elementari che risolvono problemi globali (colonie di formiche, sciami di
  particelle) e società simulate, in cui l'oggetto di studio è il collettivo
  stesso.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Gli stormi di storni sopra Termini, ricostruiti in tre dimensioni dal progetto
  StarFlag {cite}`ballerini2008interaction`, seguono una regola
  topologica: ogni uccello tiene d'occhio un numero fisso di vicini, i sei o
  sette più prossimi, e non tutti quelli che si trovano entro due metri da lui.
- È questa regola a tenere unito lo stormo quando si dirada. Con una regola
  metrica i compagni che restano dentro il raggio diminuiscono man mano che lo
  stormo si dirada. Con la regola topologica, che conta i vicini invece di
  misurarne la distanza, sette restano sette, e sono gli stessi sette: in un
  volume doppio si trovano soltanto un quarto più lontano. Le regole metriche,
  come quella dei boids {cite}`reynolds1987flocks`, tengono unito lo stormo
  molto meno.
- La tesi del capitolo: a parità di individui, è la regola di interazione a
  determinare il comportamento del gruppo. Con gli stessi individui e una
  regola diversa si ottiene un collettivo diverso.
- Definire dieci agenti è facile: bastano lo stesso modello e dieci fogli di
  istruzioni diversi {cite}`wu2024autogen`. Il costo arriva quando gli agenti
  lavorano, perché si paga ogni messaggio scritto e ogni messaggio letto. La
  squadra a cui pensare per tutto il capitolo ha tre agenti: chi coordina ed
  esegue il codice, chi lo scrive, chi controlla che si possa eseguire. La
  parte difficile viene dopo: stabilire chi parla con chi, chi decide quando le
  risposte non coincidono, e come ci si accorge che a sbagliare è il *gruppo* e
  non un singolo turno {cite}`cemri2025why`.
- Avere «più teste» aiuta solo se le teste sbagliano in modo diverso. Tre
  persone che danno la risposta giusta sette volte su dieci, votando, la danno
  quasi otto volte su dieci; ma se hanno studiato sugli stessi appunti
  sbagliati sbagliano insieme, e allora tre agenti valgono quanto uno, al costo
  di tre.
- Il caso con molti agenti non è quello di un agente solo ripetuto tante volte,
  perché per ciascuno il mondo contiene gli altri, che nel frattempo cambiano.
  Il traguardo non è più il fondo di una valle ma un equilibrio, cioè la
  situazione in cui a nessuno conviene più muoversi per primo. Un equilibrio
  non è per forza un buon risultato per tutti.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Gli stormi di storni sopra Termini, ricostruiti in 3D dal progetto
  StarFlag {cite}`ballerini2008interaction`, seguono una regola
  topologica: ogni uccello interagisce con un numero fisso di vicini più
  prossimi ($n_c = 6{,}5 \pm 0{,}9$), e non con tutti quelli entro un raggio in
  metri.
- In questo modo lo stormo resta unito anche quando si dirada, perché il grado
  di interazione non dipende dalla densità: $n_c$ è fissato, e a seguire la
  densità è semmai il raggio implicito, $r_c \propto \rho^{-1/3}$. Una regola
  metrica, come quella dei boids {cite}`reynolds1987flocks`, mantiene la
  coesione molto meno. Lo mostrano le simulazioni dello stesso lavoro, condotte
  su un modello a particelle auto-propulse in due dimensioni, in cui uno stormo
  a regola metrica si spezza in più tronconi molto più spesso di uno a regola
  topologica.
- La tesi del capitolo: a individui fissati, è la regola di interazione a
  determinare il comportamento del gruppo. Con gli stessi individui e una
  regola diversa si ottiene un collettivo diverso.
- Per istanziare dieci agenti basta una riga di codice {cite}`wu2024autogen`,
  mentre farli lavorare ha un costo: ogni messaggio è una chiamata al modello.
  La parte difficile è stabilire chi parla con chi e chi decide, e accorgersi
  che ha sbagliato il *gruppo* e non un singolo turno {cite}`cemri2025why`.
- Avere «più teste» aiuta solo se le teste sbagliano in modo indipendente
  (Condorcet: con $p = 0{,}7$, tre votanti danno $0{,}784$). Con errori
  perfettamente correlati, $n$ agenti valgono quanto uno, al costo di $n$.
- Il caso multi-agente non è quello singolo ripetuto: per ciascun agente
  l'ambiente contiene gli altri, che cambiano, e quindi non è stazionario.
  L'obiettivo diventa un equilibrio di Nash, e non un minimo di $\mathcal{L}$.
```

`````
