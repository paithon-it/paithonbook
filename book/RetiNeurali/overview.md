---
titolo_ricerca: "Reti neurali: dal neurone al percettrone multistrato"
descrizione: "Come funzionano le reti neurali: dal neurone formale al
  percettrone, l'inverno dello XOR, la backpropagation e il percettrone
  multistrato."
---
# Reti neurali: dal neurone al percettrone multistrato

```{image} ../figures/aperture/reti-neurali.png
:class: pt-apertura only-light
:width: 100%
:alt: Un neurone con i dendriti ramificati i cui rami, verso destra, diventano le linee dritte di una piccola rete di nodi.
```

```{image} ../figures/aperture/reti-neurali-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un neurone con i dendriti ramificati i cui rami, verso destra, diventano le linee dritte di una piccola rete di nodi.
```

Le reti neurali richiamano il cervello fin dal nome. Nel cervello decine di
miliardi di cellule si scambiano segnali, e da questa attività emergono la
memoria, il linguaggio e la capacità di riconoscere il volto di un amico in
mezzo alla folla. Da qui nasce un'idea seducente, vecchia quasi quanto i
calcolatori: se il cervello è fatto di neuroni, per costruire una macchina che
impara forse basta costruire dei neuroni artificiali e collegarli fra loro.

Il *deep learning* (apprendimento profondo) è l'apprendimento automatico che
usa neuroni artificiali disposti in molti strati. Uno strato è una fila di
neuroni che riceve i risultati della fila precedente, e l'aggettivo «profondo»
si riferisce al numero degli strati.

In questo capitolo costruiamo queste reti un elemento alla volta: partiamo dal
neurone singolo e dalla sua storia, e arriviamo al percettrone multistrato e
alle parti che lo compongono. Prima, però, va chiarito un equivoco che il nome
porta con sé, e che riguarda la somiglianza fra un neurone artificiale e un
neurone del cervello.

## Un'ispirazione, non una copia

Un neurone biologico riceve i segnali attraverso le sue diramazioni d'ingresso,
i **dendriti**, e li somma nel corpo cellulare. Se il totale supera una soglia,
il neurone emette un impulso, che percorre l'assone, cioè il prolungamento
d'uscita, fino ai punti di contatto con gli altri neuroni. Da questa
descrizione nasce il neurone artificiale, che è una metafora e non una copia:
un neurone reale è una cellula viva, governata da una chimica che non
riproduciamo. [Il neurone artificiale ne prende in prestito una sola
idea]{.pt-matita} (*sommare tanti segnali e decidere*) e la trasforma in
aritmetica.

`````{tab} Elementare

Una giuria deve rispondere "sì" oppure "no". Ogni giurato esprime il proprio
voto, ma i voti non contano tutti allo stesso modo: quello dell'esperto conta
più di quello del giurato distratto che siede in fondo alla sala. Il presidente
moltiplica ogni voto per la fiducia riposta in chi lo ha espresso, e poi somma
i risultati. Se il totale supera una certa soglia il verdetto è "sì",
altrimenti è "no". Un neurone artificiale fa lo stesso: riceve dei numeri in
ingresso, moltiplica ciascuno per la sua importanza, somma i risultati e
decide.

La fiducia riposta in ciascun giurato è un numero, e si chiama **peso**. Il
presidente, inoltre, ha una propria inclinazione verso il sì o verso il no già
prima di ascoltare la giuria: anche questa inclinazione è un numero, e si
chiama **bias**.

Il verdetto, un sì o un no senza vie di mezzo, non è l'unica uscita possibile,
e le reti di oggi ne preferiscono un'altra. Invece di dire solo sì, il
presidente dichiara di quanto il totale ha superato la soglia. Se il totale
resta sotto la soglia dichiara zero; se la supera, dichiara la differenza fra
il totale e la soglia. Se poi questo numero viene presentato a un'altra giuria,
la seconda giuria riceve una quantità e non un verdetto.

`````

`````{tab} Superiore

Un neurone artificiale calcola una combinazione lineare degli ingressi più un
termine costante, e applica al risultato una funzione non lineare. Dato un
vettore di input $\mathbf{x}\in\mathbb{R}^n$, le due operazioni si scrivono

$$
z = \mathbf{w}^\top \mathbf{x} + b, \qquad a = g(z).
$$

Qui $\mathbf{w}$ è il vettore dei pesi, che assegna un'importanza a ciascun
ingresso, e $b$ è il **bias**, che sposta la soglia. La somma pesata $z$ è la
**pre-attivazione**, e il valore $a$ che il neurone restituisce è
l’**attivazione**. Infine $g$ è la funzione di attivazione, che introduce la
non linearità. Può essere un gradino, una sigmoide o, come avviene oggi il più
delle volte, la ReLU $\max(0,z)$ o una sua variante (la lettera $\sigma$ resta
riservata alla sigmoide). Il nucleo del calcolo, $\mathbf{w}^\top\mathbf{x}$, è
il prodotto scalare della
{doc}`sezione di algebra lineare </Matematica/algebra-lineare>`.

`````

## 1943–1958: il neurone formale e il percettrone

La storia comincia in piena Seconda guerra mondiale. Nel 1943 il neurofisiologo
Warren McCulloch e il logico Walter Pitts pubblicano *A Logical Calculus of the
Ideas Immanent in Nervous Activity*, dove dimostrano che una rete di neuroni
"tutto-o-niente" può calcolare qualunque **funzione logica**. Una funzione
logica è una regola che riceve in ingresso dei sì e dei no e risponde sì oppure
no: ne sono esempi l’*e*, l’*o*, il *non* e tutte le regole che si ottengono
combinandoli. La loro rete, però, esisteva solo sulla carta e non imparava: il
progettista ne fissava i pesi a mano.

Il salto di qualità arriva nel 1958, quando Frank Rosenblatt presenta il
**percettrone**. Il percettrone è un neurone che, oltre a decidere, *impara*:
corregge i propri pesi in base agli errori che commette. La stampa dell'epoca
ne parla con un entusiasmo fuori misura.

`````{tab} Elementare

Il percettrone impara come un allievo seguito da un maestro severo. L'allievo
riceve un esempio e prova a rispondere sì oppure no; il maestro gli dice
soltanto se ha sbagliato. Quando la risposta è giusta, i suoi pesi restano
come sono. Se l'allievo doveva dire sì e ha detto no, alza i pesi degli
ingressi che in quell'esempio erano accesi. In questo modo, davanti allo
stesso esempio, il totale sarà più alto di prima: si avvicinerà alla soglia,
oppure la supererà. Nel caso opposto, quando doveva dire no e ha detto sì, li
abbassa. Il bias si sposta insieme ai pesi, nella stessa direzione.

Di quanto si spostano? Ogni peso cambia di un passo di correzione, stabilito
prima di cominciare, moltiplicato per il valore del suo ingresso. Un ingresso
acceso, che vale uno, sposta il suo peso di un passo intero, mentre un
ingresso spento non lo sposta affatto. Nessuno ha scritto per l'allievo la
regola con cui rispondere: la ricava lui stesso dai propri errori.

Questo modo di imparare ha una garanzia, che vale a una condizione. [Se esiste
un modo di pesare gli ingressi che dia la risposta giusta su tutti gli esempi
del maestro, l'allievo lo trova di sicuro]{.pt-matita}. Dopo un numero finito
di correzioni smette di sbagliare, e da quel momento i pesi non cambiano più.
Se invece un modo simile non esiste, l'allievo non si ferma mai: corregge la
risposta a un esempio e così ne sbaglia un altro, poi torna indietro, e
ricomincia da capo. Dall'esterno, però, non si può sapere quanto manchi alla
fine: si vede una risposta alla volta, e finché l'allievo ogni tanto sbaglia
non si capisce se è a un passo dalla soluzione o se continuerà così senza
arrivarci mai.

`````

`````{tab} Superiore

Il percettrone produce una decisione binaria

$$
\hat{y} = g(\mathbf{w}^\top \mathbf{x} + b),
$$

dove $g$ è la funzione a gradino ($g(z)=1$ se $z\ge 0$, $0$ altrimenti). I
parametri si aggiornano con la **regola di apprendimento del percettrone**, che
si applica a ogni esempio $(\mathbf{x}, y)$ classificato male:

$$
\mathbf{w} \leftarrow \mathbf{w} + \eta\,(y - \hat{y})\,\mathbf{x},
\qquad
b \leftarrow b + \eta\,(y - \hat{y}),
$$

dove $y\in\{0,1\}$ è l'etichetta corretta, $\hat{y}$ è la predizione ed
$\eta>0$ è il learning rate. Per questa regola vale il **teorema di
convergenza**: [se i dati sono linearmente separabili, la regola trova in un
numero finito di passi un iperpiano che li separa]{.pt-matita}. Il teorema non
compare nell'articolo del 1958, che presenta il modello: la dimostrazione
arriva con *Principles of Neurodynamics* del 1962
{cite}`rosenblatt1962principles`, e le forme rigorose che si citano oggi si
devono a Novikoff {cite}`novikoff1962convergence` e a Block. Se i dati non sono
separabili, il teorema non garantisce la convergenza.

`````

## L'inverno: lo scandalo dello XOR (1969)

Nel 1969 Marvin Minsky e Seymour Papert pubblicano *Perceptrons*
{cite}`minsky1969perceptrons`, un libro di matematica rigorosa, passato alla
storia per un risultato che non dimostra.

Il risultato riguarda i limiti del neurone singolo. [Un neurone solo, quando
deve dividere i casi in due gruppi, sa tracciare una linea retta e
nient'altro]{.pt-matita}: separa soltanto i casi che una retta può dividere, e
che per questo si dicono linearmente separabili. Ne segue che esistono regole
semplicissime che un neurone solo non può riprodurre, perché per separarne i
casi una retta non basta. L'esempio che tutti ricordano è lo **XOR**, l’"o
esclusivo". Nel 1969 questo limite era già ben noto: è un'osservazione di poche
righe, che i due autori danno per conosciuta. I teoremi che il libro dimostra
davvero sono diversi e più forti, e li racconta la sezione sul
{doc}`percettrone <percettrone>`.

Negli anni successivi al 1969 i fondi destinati alle reti neurali passarono
all'altra intelligenza artificiale, quella dei programmi basati su regole
scritte a mano, e dopo il 1973 diminuirono per l'intero campo. Per le reti
neurali fu un lungo inverno: fra il libro di Minsky e Papert e la ripresa
trascorsero quasi vent'anni. Quanta parte della responsabilità spetti a quel
libro è ancora oggetto di discussione, ma con ogni probabilità è meno di quanta
gliene attribuisca il racconto più diffuso. La sezione sul percettrone
riprende anche questo argomento.

`````{tab} Elementare

Lo XOR risponde "vero" quando i due ingressi sono diversi (uno acceso e uno
spento) e "falso" quando sono uguali. Scriviamo $1$ per acceso e $0$ per
spento: le combinazioni possibili sono quattro, e sono $(0,0)$, $(0,1)$, $(1,0)$
e $(1,1)$. Riportiamole su un foglio a quadretti, con la prima cifra di ogni
coppia in orizzontale e la seconda in verticale: i quattro casi diventano i
quattro angoli di un quadrato. I due "veri", $(0,1)$ e $(1,0)$, occupano due
angoli opposti; i due "falsi", $(0,0)$ e $(1,1)$, occupano gli altri due,
anch'essi opposti fra loro. Ora prova a separare i veri dai falsi tracciando
una sola retta: è impossibile, perché qualunque retta tu tracci lascia sempre
un angolo dalla parte sbagliata.

Perché un neurone può tracciare soltanto una retta? La ragione sta nel calcolo
che esegue: moltiplica ogni ingresso per il suo peso, somma i risultati e
confronta il totale con una soglia. Sul foglio a quadretti, i punti in cui il
totale è esattamente uguale alla soglia sono tutti allineati e formano una
linea retta. Da una parte di questa retta il neurone risponde sì, dall'altra
risponde no. Cambiando i pesi la retta si inclina e cambiando il bias si
sposta, ma resta sempre una retta. Un percettrone singolo non sa disegnare
altro, e quindi non imparerà mai lo XOR. (Che quei punti siano allineati non va
creduto sulla parola: la sezione sul percettrone ne calcola tre, con numeri
veri, e li trova sulla stessa retta.)

`````

`````{tab} Superiore

Lo XOR associa alle quattro coppie di ingressi i seguenti valori:
$(0,0)\to 0$, $(0,1)\to 1$, $(1,0)\to 1$, $(1,1)\to 0$. Un percettrone realizza
un separatore lineare $\mathbf{w}^\top\mathbf{x}+b=0$, cioè un iperpiano, e per
questo può risolvere solo problemi **linearmente separabili**. Lo XOR non è
linearmente separabile. Poiché il gradino risponde $1$ quando $z\ge 0$,
servirebbero $\mathbf{w}$ e $b$ tali che $w_1 x_1 + w_2 x_2 + b$ risulti non
negativo sui due punti con etichetta $1$ e negativo sugli altri due. Valori
simili non esistono (la dimostrazione, in due righe, sta nella sezione sul
percettrone).

La soluzione (disporre più neuroni in strati) era nota già allora, ma mancava
un metodo collaudato per addestrare una rete così costruita. Gli stessi Minsky
e Papert osservavano che per la macchina a più strati nessuno disponeva di un
teorema che ne garantisse l'apprendimento. Il libro contribuì a raffreddare gli
entusiasmi e a spostare risorse verso l'AI simbolica; nel decennio successivo,
con il rapporto Lighthill del 1973, i tagli colpirono l'intero campo. È questo
il primo "inverno" delle reti neurali, e la storiografia recente invita a non
attribuirlo a un libro solo {cite}`olazaran1996sociological`.

`````

## La rinascita: la backpropagation (1986)

La soluzione era sotto gli occhi di tutti: se un neurone solo non basta, se ne
usano di più, disposti in strati. Restava però una domanda: quale risposta
dovrebbero dare i neuroni degli strati intermedi? Per i neuroni dell'ultimo
strato lo sappiamo, perché ogni esempio di addestramento è accompagnato dalla
risposta giusta, che si chiama **etichetta** (ad esempio «questa foto è un
gatto»). Per i neuroni intermedi nessuno ha indicato quale sia la risposta
giusta.

A questa domanda risponde la **backpropagation** (retropropagazione
dell'errore), che David Rumelhart, Geoffrey Hinton e Ronald Williams resero
celebre nel 1986 con un articolo su *Nature*. L'algoritmo aveva dei precursori,
dal controllo ottimo dei primi anni Sessanta a Seppo Linnainmaa nel 1970, ma è
stato quel lavoro a farne lo standard. La sezione sulla
{doc}`backpropagation <backpropagation>` racconta la storia di questi
precursori.

`````{tab} Elementare

Una fila di specchietti fa rimbalzare il raggio di un puntatore laser, che
dovrebbe arrivare su un segno tracciato sul muro, ma il punto luminoso cade due
dita più in là. Quale specchietto è storto? Guardandoli uno per uno non si
capisce, perché nessuno ha scritto quale sia l'inclinazione giusta degli
specchietti in mezzo alla fila: l'unica cosa che si vede è il punto in cui il
raggio arriva.

Un modo ovvio per scoprirlo ci sarebbe: ruotare di poco il primo specchietto,
osservare dove si sposta il punto e rimettere lo specchietto com'era. Poi si fa
lo stesso con il secondo, con il terzo e con tutti gli altri. Con dieci
specchietti è possibile; con dieci milioni no, perché a ogni prova il raggio
deve ripercorrere tutta la fila.

[La backpropagation percorre la fila una volta sola, e
all'indietro]{.pt-matita}: parte dal punto sbagliato sul muro e risale da uno
specchietto al precedente. A ogni specchietto arriva un numero già calcolato,
che misura l'effetto di tutto il tratto di fila che viene dopo di lui. Per
sapere quanto conta quello specchietto basta moltiplicare questo numero per
quanto lo specchietto stesso, ruotato di poco, devia il raggio. Gli effetti
lungo la fila si moltiplicano così uno dopo l'altro, come i giri degli
ingranaggi della
{doc}`regola della catena </Matematica/analisi-ottimizzazione>`. Il numero
aggiornato passa poi allo specchietto precedente. Alla fine ogni specchietto sa
di quanto sposterebbe il punto se venisse ruotato di poco, e il percorso
all'indietro è costato quanto un paio di percorsi in avanti, non quanto dieci
milioni.

Tutto questo funziona perché, quando si ruota uno specchietto, il punto scorre
sul muro. Se invece saltasse di colpo da una posizione all'altra, come il
verdetto della giuria, che passa da no a sì tutto in una volta, la domanda «di
quanto si sposta ruotandolo di poco» non avrebbe risposta. Una rotazione
piccola, infatti, non lo sposterebbe affatto, oppure lo farebbe saltare.

A questo punto gli specchietti si correggono: quello che sposta di più il punto
riceve la correzione più grande, e quello che quasi non conta resta quasi
fermo. Ogni correzione, comunque, è piccola, perché il calcolo appena fatto
vale solo finché le rotazioni restano piccole. Questo procedimento, che risale
la fila e poi corregge, si ripete su migliaia di esempi. In questo modo
imparano anche i neuroni in mezzo alla fila, quelli per i quali nessuno ha mai
scritto la risposta giusta. Si chiamano **neuroni nascosti**, e il nome indica
soltanto che non si affacciano né sull'ingresso né sull'uscita.

`````

`````{tab} Superiore

Si definisce una perdita derivabile $\ell(\hat{\mathbf{y}}, \mathbf{y})$ sul
singolo esempio, e la sua media sugli esempi costituisce la loss
$\mathcal{L}(\theta)$. Tutti i parametri $\theta$ (pesi e bias di ogni strato)
si aggiornano poi con la discesa del gradiente:

$$
\theta \leftarrow \theta - \eta\,\nabla_\theta \mathcal{L}.
$$

Il gradiente rispetto ai pesi degli strati profondi si calcola applicando la
regola della catena strato per strato, propagando l'errore dall'uscita verso
l'ingresso. Il procedimento è efficiente perché riutilizza i calcoli che le
derivate hanno in comune; di conseguenza [il costo di una passata all'indietro
è dello stesso ordine di quello di una passata in avanti]{.pt-matita}.

`````

## L'anatomia di un percettrone multistrato

Il modello che nasce da questa storia è il **percettrone multistrato** (MLP,
*multilayer perceptron*). I suoi neuroni sono disposti in file, e ogni fila è
uno strato: l'uscita di uno strato è l'ingresso dello strato successivo. Il
primo strato, da cui entrano i dati, si chiama **strato di input**, e l'ultimo,
che produce la risposta, si chiama **strato di output**. Gli strati intermedi,
che non ricevono direttamente i dati e non producono la risposta, sono gli
**strati nascosti** ({numref}`fig-percettrone-multistrato`). Nella figura ogni
cerchio è un neurone e ogni collegamento è un peso.

```{figure} ../figures/percettrone-multistrato.svg
:name: fig-percettrone-multistrato
:alt: Diagramma di un percettrone multistrato con tre nodi di input, quattro nodi nello strato nascosto e due nodi di output, tutti collegati tra strati adiacenti.
:width: 85%

Un percettrone multistrato: lo strato di input (3 neuroni) passa i dati a uno
strato nascosto (4 neuroni), che a sua volta alimenta lo strato di output
(2 neuroni). Ogni collegamento porta un peso; l'informazione va da sinistra
a destra.
```

Nessuna formula stabilisce quanti strati nascosti usare, né quanti neuroni
mettere in ciascuno: la struttura 3-4-2 della figura è un esempio, e nella
pratica questi numeri si scelgono per tentativi. Quando si aggiungono strati,
cambia la forma del confine con cui la rete separa i casi
({numref}`fig-confini-multistrato`).

```{figure} ../figures/reti-multistrato.svg
:name: fig-confini-multistrato
:alt: "Tre riquadri sugli stessi quattro punti, due pieni e due vuoti. Con un solo neurone il confine fra i due gruppi è una riga dritta. Con uno strato nascosto diventa una regione triangolare, ottenuta combinando tre righe. Con più strati le regioni si compongono in una figura chiusa a venti lati, che da lontano sembra una curva ma conserva gli spigoli."
:width: 100%

Gli stessi quattro punti, separati da tre confini diversi. Un neurone solo li
separa con una retta. Uno strato nascosto combina più rette e delimita una
regione chiusa, che una retta sola non poteva dare. Aggiungendo strati le
regioni si combinano fra loro e il bordo acquista molti lati, senza che serva
uno strato smisurato.
```

I quattro punti della figura sono un caso più facile dello XOR, perché basta
una sola retta a separarli. Sono stati scelti per mostrare quali confini
diventano possibili a mano a mano che gli strati aumentano, e non perché
richiedano confini simili. La soluzione dello XOR arriva nella
{doc}`sezione sul percettrone <percettrone>`. La lezione, però, è la stessa: il
limite del percettrone non stava nel modo in cui imparava. Una retta sola,
comunque la si orienti, non può separare i quattro casi dello XOR. [Serviva un
secondo strato, non un addestramento migliore]{.pt-matita}.

Nel passaggio dal primo riquadro al secondo la rete acquista una capacità che
prima non aveva. Un neurone solo traccia una retta e nient'altro, quindi non
può ottenere un confine chiuso, comunque lo si addestri. Due rette che si
incrociano delimitano già uno spicchio, e tre rette delimitano un triangolo,
che è il confine del secondo riquadro.

Nel passaggio dal secondo riquadro al terzo, invece, la rete non acquista
capacità nuove: ottiene lo stesso risultato con meno neuroni. A un contorno
come quello del terzo riquadro si arriverebbe anche con un solo strato
nascosto, purché contenga un numero abbastanza grande di neuroni. Per certe
forme quell’«abbastanza» diventa un numero fuori portata, mentre bastano due o
tre strati di pochi neuroni. È questa la ragione per cui le reti si
costruiscono profonde.

`````{tab} Elementare

I tre tipi di strato hanno tre ruoli diversi. Lo strato di input non calcola
nulla: è la porta da cui entrano i dati, qui i tre numeri che descrivono
l'esempio. Gli strati nascosti sono la fabbrica, dove ogni neurone combina ciò
che riceve e passa allo strato successivo un risultato più elaborato.

In una rete che guarda fotografie, ad esempio, i neuroni del primo strato
reagiscono a particolari minimi, come un bordo fra una zona chiara e una scura
o una macchia di colore. Quelli del secondo strato combinano questi bordi e
reagiscono a un angolo o a un cerchietto; negli strati successivi si arriva a
un occhio, a un muso, a una faccia intera. Nessuno ha insegnato ai neuroni a
che cosa reagire: questa suddivisione del lavoro nasce dall'addestramento.

Lo strato di output raccoglie questi risultati e produce la risposta: qui sono
due numeri, che possono indicare, per esempio, quanto la rete è convinta di
ciascuna delle due risposte possibili ("gatto" o "cane").

Fino a che punto può arrivare una pila di strati come questa? Può disegnare
qualunque forma: con abbastanza neuroni una rete traccia il contorno che le si
chiede, con la precisione che si vuole. È dimostrato che i pesi adatti
esistono, ma la dimostrazione non dice quali siano: chi addestra una rete li
cerca per tentativi guidati, e nessuno gli garantisce che li troverà.

Tutto questo vale però a una condizione: fra uno strato e l'altro deve avvenire
un'operazione che non sia soltanto moltiplicare e sommare. Se ogni strato si
limitasse a moltiplicare e sommare, dieci strati uno dopo l'altro darebbero lo
stesso risultato di uno solo, e la pila non servirebbe a niente. Succede come
con le moltiplicazioni: moltiplicare per $2$ e poi per $3$ è come moltiplicare
per $6$.

`````

`````{tab} Superiore

Con un solo strato nascosto, l'MLP calcola

$$
\mathbf{h} = g\!\left(\mathbf{W}^{[1]}\mathbf{x} + \mathbf{b}^{[1]}\right),
\qquad
\hat{\mathbf{y}} = \varphi\!\left(\mathbf{W}^{[2]}\mathbf{h} + \mathbf{b}^{[2]}\right).
$$

Qui $\mathbf{W}^{[1]}\in\mathbb{R}^{4\times 3}$ e
$\mathbf{W}^{[2]}\in\mathbb{R}^{2\times 4}$ sono le matrici dei pesi e
$\mathbf{b}^{[1]}, \mathbf{b}^{[2]}$ sono i bias; $g$ è la non linearità dello
strato nascosto (tipicamente ReLU) e $\varphi$ è l'attivazione d'uscita (per
esempio softmax). L'indice in alto fra parentesi quadre indica il numero dello
strato, con una convenzione che resta la stessa in tutto il libro; le parentesi
tonde servono a distinguere gli esempi, come in $\hat{y}^{(i)}$.

La capacità espressiva dell'MLP deriva dall'alternanza di trasformazioni
lineari e non lineari. Il **teorema di approssimazione universale** garantisce
infatti che una rete con un solo strato nascosto abbastanza ampio può
approssimare, con errore arbitrariamente piccolo, qualunque funzione continua
su un insieme compatto. Il teorema è stato dimostrato dapprima per attivazioni
limitate, come la sigmoide ({cite}`cybenko1989approximation`;
{cite}`hornik1991approximation`), e vale per ogni $g$ non polinomiale che sia
continua a tratti e localmente limitata, ReLU compresa, con lo strato d'uscita
lineare ({cite}`leshno1993multilayer`).

Si tratta però di un teorema di esistenza: afferma che i pesi giusti esistono,
non che la discesa del gradiente li trovi. Non stabilisce nemmeno quanto debba
essere ampio lo strato, perché nell'enunciato l'espressione "abbastanza ampio"
non è quantificata. Nel caso peggiore il numero di neuroni è proibitivo. Per
approssimare a meno di $\varepsilon$ ogni funzione di $n$ variabili con $s$
derivate limitate basta un numero di neuroni dell'ordine di
$\varepsilon^{-n/s}$ {cite}`mhaskar1996neural`, e se i pesi dipendono con
continuità dalla funzione ne servono altrettanti {cite}`devore1989optimal`.
Questo numero è esponenziale in $n$, e per una funzione generica è fuori
portata già quando l'ingresso è un'immagine piccola. Per questo motivo il
teorema è meno rassicurante di quanto sembri.

Il caso peggiore non riguarda però tutte le funzioni. Se la trasformata di
Fourier della funzione ha primo momento finito $C_f$, Barron
{cite}`barron1993universal` mostra che $k$ neuroni sigmoidali danno un errore
quadratico dell'ordine di $C_f^2/k$, in cui non compare alcun termine
esponenziale in $n$ (la dipendenza dalla dimensione è assorbita da $C_f$).

In ogni caso la non linearità $g$ è essenziale: senza di essa due strati
lineari equivarrebbero a uno solo.

Come si interpreta allora la {numref}`fig-confini-multistrato`? Il teorema di
approssimazione universale non aiuta, perché non dice nulla sull'efficienza:
afferma soltanto che un solo strato basta, purché sia ampio a piacere.
Occorrono altri risultati, i **teoremi di separazione**, che procedono per
esibizione. Mostrano una funzione che una rete profonda calcola con pochi
neuroni e che una rete meno profonda può approssimare solo con una larghezza
esponenziale.

Telgarsky {cite}`telgarsky2016benefits` costruisce funzioni di una variabile,
lineari a tratti (il loro grafico è una sega dai molti denti). Una rete
profonda le rappresenta con pochi neuroni per strato, mentre una rete di pochi
strati richiederebbe un numero di neuroni esponenziale nella profondità a cui
si rinuncia. Eldan e Shamir {cite}`eldan2016power` ottengono un risultato
analogo in $n$ dimensioni per la minima differenza di profondità possibile, da
due strati nascosti a uno. Esiste infatti una funzione che due strati nascosti
realizzano con larghezza polinomiale in $n$ e che uno strato solo non
approssima senza larghezza esponenziale in $n$.

Sono funzioni costruite appositamente, e il risultato non vale per tutte le
funzioni. Basta però a mostrare che la profondità può ottenere con pochi
neuroni ciò che la sola larghezza raggiunge a un costo esponenziale.

Nel terzo riquadro il confine è disegnato con gli spigoli per una ragione
precisa. Con la ReLU la rete è lineare a tratti, e il confine resta un
poligono: i suoi lati aumentano a mano a mano che gli strati si accumulano,
finché da lontano il poligono sembra una curva. Il confine è curvo in senso
proprio solo con attivazioni derivabili, come la sigmoide o la tangente
iperbolica.

`````

## Neurone, attivazione, loss, backpropagation

L'MLP si può scomporre in quattro elementi, e a ciascuno è dedicata una delle
sezioni che seguono.

Il primo è il {doc}`percettrone <percettrone>`, il neurone singolo con la
regola con cui impara: è l'elemento di base della rete, e il suo limite spiega
tutto il resto. Il secondo sono le
{doc}`funzioni di attivazione <funzioni-attivazione>`, l'operazione che deve
avvenire fra uno strato e l'altro perché dieci strati non equivalgano a uno
solo.

Il terzo è la {doc}`loss <da-dove-viene-la-loss>`, il numero che dice quanto la
rete ha sbagliato e che l'addestramento cerca di ridurre. La sua forma dipende
dal tipo di risposta richiesta, e prima di ridurla bisogna costruirla. Il
quarto è la {doc}`backpropagation <backpropagation>`, il meccanismo con cui
l'errore risale la rete e indica a ogni peso di quanto deve cambiare.
Alla backpropagation si accompagna la discesa del gradiente, che applica queste
correzioni a piccoli passi, sempre nella direzione che fa diminuire l'errore.
Il gradiente è il vettore delle pendenze della loss, una per ogni peso, cioè il
vettore delle sue derivate parziali. Indica la direzione in cui la loss cresce
più rapidamente, e la discesa procede nel verso opposto.

Restano fuori da questo elenco due scelte pratiche, che vengono riprese nella
sezione su {doc}`ottimizzazione e regolarizzazione
</DeepLearning/ottimizzazione-regolarizzazione>`. La prima è da quali valori
far partire i pesi. La seconda è come impedire che una rete impari a memoria
gli esempi che ha visto, invece della regola che li governa: quando questo
accade, la rete sbaglia sui casi nuovi.

In definitiva, tutto ciò che viene dopo (la visione artificiale, il linguaggio,
i modelli che generano immagini e testo) è fatto degli stessi elementi: strati
di pesi, attivazioni, una loss e la backpropagation. Cambiano le architetture
in cui questi elementi sono combinati, ciascuna pensata per i propri dati.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il neurone artificiale prende dal neurone vero *una sola idea*: sommare dei
  segnali, dando a ciascuno un'importanza diversa, e decidere. Il resto è una
  metafora, non una copia.
- McCulloch e Pitts, nel 1943, descrivono il neurone come una semplice regola
  di calcolo; Rosenblatt, nel 1958, lo fa *imparare*: gli mostri degli esempi,
  e lui corregge i propri pesi.
- Un neurone solo sa dividere i casi soltanto con una retta, e per lo XOR una
  retta che li divida non esiste: nel 1969 il libro di Minsky e Papert lo
  ricorda a tutti. Quel libro contribuì agli anni di disinteresse e di tagli ai
  fondi che seguirono, ma non li determinò da solo. Le reti restavano ferme
  anche per una ragione tecnica: nessuno sapeva come correggere i neuroni in
  mezzo.
- La backpropagation (1986) risponde alla domanda che teneva ferme le reti:
  come si correggono i neuroni in mezzo, quelli per i quali nessuno ha
  scritto la risposta giusta.
- Una rete è una pila di strati: i dati entrano, attraversano uno o più strati
  che li rielaborano, e dall'ultimo esce la risposta. Fra uno strato e l'altro
  deve avvenire un'operazione che non sia soltanto moltiplicare e sommare,
  altrimenti dieci strati uno dopo l'altro equivalgono a uno solo.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il neurone artificiale prende dal neurone biologico *una sola idea*: sommare
  ingressi pesati e decidere. Il resto è una metafora, non una copia.
- McCulloch e Pitts {cite}`mcculloch1943logical` formalizzano il neurone;
  Rosenblatt {cite}`rosenblatt1958perceptron` lo fa *imparare* con il
  percettrone.
- Un percettrone singolo è un classificatore lineare e non risolve lo XOR.
  *Perceptrons* {cite}`minsky1969perceptrons` non dimostra questo risultato,
  che era già noto: dimostra che nel suo modello il costo di certi predicati
  cresce con la dimensione dell'ingresso, e sul multistrato avanza una
  congettura, non un teorema.
- La backpropagation (Rumelhart, Hinton, Williams, 1986) rende
  addestrabili gli strati nascosti: è la rinascita del campo.
- Un MLP mette in sequenza input → strati nascosti → output, alternando
  trasformazioni lineari e non linearità. Il teorema di approssimazione
  universale garantisce l'esistenza dei pesi giusti per ogni attivazione non
  polinomiale (continua a tratti e localmente limitata); non garantisce che la
  discesa del gradiente li trovi, né dice quanti neuroni servano.
```

`````
