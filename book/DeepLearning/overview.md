---
titolo_ricerca: "Deep learning: perché la profondità conta"
descrizione: "Che cos'è il deep learning: feature apprese dalla rete,
  rappresentazioni gerarchiche, ruolo di dati e calcolo, e perché una rete
  profonda batte una larga."
---
# Deep Learning: perché la profondità conta

```{image} ../figures/aperture/deep-learning.png
:class: pt-apertura only-light
:width: 100%
:alt: Tre lastre sovrapposte: nella più bassa poche linee inclinate, in quella di mezzo angoli e curve, in cima il muso di un gatto composto da quei tratti.
```

```{image} ../figures/aperture/deep-learning-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Tre lastre sovrapposte: nella più bassa poche linee inclinate, in quella di mezzo angoli e curve, in cima il muso di un gatto composto da quei tratti.
```

Un elettrodo sottile è infilato nella corteccia visiva di un gatto, e davanti
agli occhi dell'animale c'è uno schermo su cui si proiettano forme luminose.
Con questo esperimento, nel 1959, due neuroscienziati, David Hubel e Torsten
Wiesel, scoprirono che certi neuroni si attivavano solo quando sullo schermo
compariva una linea con una precisa inclinazione {cite}`hubel1959receptive`.
Quei neuroni si comportavano come rivelatori di bordi. Tre anni dopo i due
mostrarono che altri neuroni, più a valle, combinavano quelle risposte in
configurazioni più complesse {cite}`hubel1962receptive`.

Per quel lavoro Hubel e Wiesel ricevettero il premio Nobel nel 1981. La
gerarchia che avevano descritto, in cui si passa dal semplice al complesso,
ispirò le prime reti artificiali a strati per la visione, e il deep learning
riprende la stessa idea: costruire la percezione a strati.

Questa idea è anche il primo indizio per rispondere alla domanda con cui si
chiudeva la {doc}`sezione finale del capitolo sull'efficienza
</Efficienza/far-rispondere-in-fretta>`: perché una rete sia fatta di molti
strati sottili invece che di uno solo largo. Una metà della risposta è quella
suggerita dall'esperimento sul gatto: le caratteristiche si costruiscono una
sopra l'altra. L'altra metà viene dal calcolo di quanti neuroni servirebbero a
uno strato solo per fare lo stesso lavoro.

In questo capitolo vediamo innanzitutto che cosa cambia quando le feature non
si scrivono a mano ma si imparano dai dati, e come si dispongono in una
gerarchia che va dai bordi agli oggetti. Ci chiediamo poi quali condizioni
abbiano fatto esplodere il deep learning, e che cosa la profondità dia in più
della larghezza. Seguono le reti convoluzionali, le tecniche che fanno
funzionare le reti profonde, le architetture che hanno fatto la storia,
l'apprendimento multi-compito e il meta-apprendimento.

## Le feature si imparano, non si scrivono a mano

Il machine learning classico e il deep learning si distinguono per *chi* decide
quali caratteristiche dei dati contano. Queste caratteristiche prendono il nome
di **feature**: sono i numeri che descrivono un dato, e su di essi il modello
esegue i suoi calcoli.

`````{tab} Elementare

Nel machine learning classico una persona esperta deve prima trasformare i dati
grezzi in "ingredienti" utili al modello. Per riconoscere un gatto in una foto,
ad esempio, qualcuno scrive a mano il codice che conta i bordi, misura quanta
parte dell'immagine è arancione o grigia e individua gli angoli. Queste
caratteristiche, scelte da una persona, si chiamano
**feature ingegnerizzate**. Solo dopo questo lavoro il modello impara a
distinguere i gatti dai cani.

Il deep learning procede in un altro modo: alla rete dai i pixel grezzi, ed è
la rete, mentre si addestra, a ricavare da sé gli ingredienti giusti.

In cucina la differenza si vede bene: basta confrontare due cuochi. Al primo
le verdure arrivano già tagliate da un fornitore, sempre allo stesso modo, a
cubetti da un centimetro, perché così è stato deciso una volta per tutte. Il
cuoco cucina e manda il piatto in sala, e il cliente gli fa sapere quanto il
piatto si è avvicinato a quello che desiderava.

Quel giudizio, però, arriva fino ai fornelli e non va oltre: il cuoco può
correggere la cottura, ma il fornitore continua a tagliare come ha sempre
fatto, anche se il piatto torna indietro per dieci sere di fila. Se poi con il
taglio è andata persa la parte buona, ad esempio la punta degli asparagi finita
nello scarto, la cottura non ha modo di recuperarla.

Al secondo cuoco, invece, arriva la verdura intera, e a tagliarla è lui. Il
giudizio del cliente percorre all'indietro tutta la catena, dalla sala ai
fornelli e dai fornelli al tagliere, e la sera dopo cambiano insieme la cottura
e il taglio. Nessuno ha detto al cuoco che gli asparagi vanno tagliati in
diagonale: ci arriva da solo, perché con quel taglio i piatti tornano indietro
meno spesso. In altre parole, [il taglio non è più una regola fissa decisa da
qualcun altro: si impara, come si impara la cottura]{.pt-matita}.

`````

`````{tab} Superiore

In una pipeline classica di visione artificiale un estrattore fisso, progettato
a mano (SIFT, HOG, filtri di Gabor), associa all'immagine un vettore di feature
$\phi(\mathbf{X})$, e su questo vettore si addestra un classificatore $h$.
L'estrattore $\phi$ resta congelato, cioè non apprende nulla dai dati.

Una rete profonda è invece una composizione di trasformazioni parametriche

$$
f_\theta = f_L \circ f_{L-1} \circ \dots \circ f_1 ,
$$

dove $L$ è il numero di strati. Di norma ogni strato ha la forma
$f_\ell(\mathbf{Z}) = g(\mathbf{W}^{[\ell]} \mathbf{Z} + \mathbf{b}^{[\ell]})$,
in cui $\mathbf{W}^{[\ell]}$ è la matrice dei pesi, $\mathbf{b}^{[\ell]}$ il
vettore dei bias e $g$ la funzione di attivazione, applicata elemento per
elemento. Quando gli esempi sono più di uno, $\mathbf{Z}$ ne contiene uno per
colonna e il bias si somma a ogni colonna. Esistono anche strati di forma
diversa, come il pooling.

Tutti i parametri $\theta$, dal primo strato all'ultimo, vengono ottimizzati
insieme (*end-to-end*): la discesa del gradiente minimizza la loss
$\mathcal{L}$, e la retropropagazione calcola il gradiente della loss rispetto
a ciascun parametro. In questo modo [l'estrazione delle feature diventa parte
del modello e viene appresa, invece di restare una fase fissa che lo
precede]{.pt-matita}. Questo approccio prende il nome di
**representation learning**.

`````

## Rappresentazioni gerarchiche: dai bordi agli oggetti

Una rete profonda è una sequenza di strati: il primo riceve i numeri
dell'immagine, e ciascuno dei successivi riceve l'uscita dello strato che lo
precede. Ogni neurone calcola una somma pesata dei suoi ingressi e applica al
risultato la funzione di attivazione, ad esempio la ReLU. L'uscita di uno
strato è la sua **rappresentazione** dell'ingresso, e poiché ogni
rappresentazione è costruita sulla precedente, le rappresentazioni di una rete
sono gerarchiche. Che cosa rappresenta, in concreto, ciascuno strato?

Una risposta arrivò nel 2014 dal lavoro di Zeiler e Fergus
{cite}`zeiler2014visualizing`, che trovarono il modo di visualizzare ciò che
ogni strato rappresenta in una rete convoluzionale, il tipo di rete progettato
per le immagini ({doc}`reti convoluzionali
</DeepLearning/reti-convoluzionali>`). Il loro metodo consiste nel risalire,
per ogni neurone, alla forma che lo fa attivare.

Il risultato somigliava in modo sorprendente a ciò che Hubel e Wiesel avevano
osservato nella corteccia visiva. I primi strati rispondono a bordi e linee
orientate. Gli strati intermedi rispondono a parti riconoscibili (un occhio,
una ruota) e a *texture*, cioè a trame che si ripetono, come quella di una
stoffa o del pelo di un animale. Gli ultimi strati rispondono a oggetti
interi. In altri termini, [l'astrazione si costruisce con la profondità, un
livello alla volta]{.pt-matita} ({numref}`fig-gerarchia-feature`).

```{figure} ../figures/gerarchia-feature.svg
:name: fig-gerarchia-feature
:alt: Quattro riquadri affiancati mostrano come una rete profonda costruisce la percezione a strati, dai pixel dell'immagine ai bordi, alle parti, fino all'oggetto intero riconosciuto.
:width: 92%

Come una rete profonda "vede" un gatto. Da sinistra a destra: i pixel grezzi,
i bordi e le linee dei primi strati, le texture e le parti degli strati
intermedi, l'oggetto intero riconosciuto dagli ultimi strati.
```

`````{tab} Elementare

Hai davanti una scatola di mattoncini e vuoi costruire un gatto. Cominci dai
pezzi più piccoli: tratti dritti, curve, angoli. Poi combini quei pezzi in
parti riconoscibili: con due cerchi fai gli occhi, con due triangoli le
orecchie. Alla fine metti insieme le parti e ottieni il gatto intero.

A ogni passaggio ciò che costruisci occupa più spazio sul tavolo. Un tratto
dritto sta in un dito di spazio; una parte fatta con due triangoli, come le
orecchie, occupa mezzo palmo; il gatto finito copre tutto il tavolo. Nessuno
ha ingrandito i pezzi di proposito: la superficie cresce perché ogni parte
riunisce pezzi che a loro volta ne avevano già riuniti altri.

La rete procede allo stesso modo, senza che qualcuno glielo insegni: nessuno le
dice "questo è un occhio". Impara da sola che, per riconoscere i gatti nelle
foto, conviene prima trovare i bordi, poi comporre i bordi in parti, e infine
comporre le parti in animali.

I pezzi più piccoli, però, non hanno niente che appartenga soltanto al gatto.
Tratti dritti, curve e angoli servono tali e quali a chi vuole costruire un
cane, una moto o una casa; sono le orecchie a punta a servire solo per i
gatti. Per questo chi ha passato mesi a costruire gatti non ricomincia da capo
quando gli chiedono una moto: tiene i pezzi piccoli così come sono, rifà
soltanto le ultime parti, e in un pomeriggio ha finito.

`````

`````{tab} Superiore

La proprietà da cui dipende la gerarchia è la **composizionalità**. Ogni
feature map dello strato $\ell$ è una funzione non lineare delle feature map
dello strato precedente, e componendo funzioni non lineari si possono
rappresentare forme via via più complesse. Che la complessità delle forme a
cui i neuroni rispondono cresca con la profondità, però, è un fatto empirico,
e lo mostrano le visualizzazioni di Zeiler e Fergus.

In una rete convoluzionale con la profondità cresce anche il
**campo recettivo** (*receptive field*), cioè la porzione di immagine che un
neurone "vede". Per un neurone dello strato $\ell$ questa porzione è tanto più
ampia quanto maggiore è $\ell$, perché il neurone aggrega le uscite di neuroni
che a loro volta aggregano porzioni più piccole.

Formalmente, la rappresentazione allo strato $\ell$ è
$\mathbf{Z}^{[\ell]} = f_\ell(\mathbf{Z}^{[\ell-1]})$, dove
$\mathbf{Z}^{[0]} = \mathbf{X}$ è l'immagine di ingresso. Le
$\mathbf{Z}^{[\ell]}$ dei primi strati codificano feature locali e generiche
(i bordi, condivisi tra compiti diversi); le $\mathbf{Z}^{[\ell]}$ degli
strati profondi codificano feature astratte e specifiche del compito (le
categorie di oggetti). È questa gerarchia a rendere efficace il
*transfer learning*: i primi strati, appresi su un dataset enorme, si
riutilizzano quasi invariati su problemi nuovi, mentre gli ultimi vanno
riaddestrati {cite}`yosinski2014transferable`.

`````

## Dati, calcolo e algoritmi

Chi si avvicina al deep learning per la prima volta scopre con sorpresa che
l'algoritmo con cui queste reti si addestrano non è recente. Questo algoritmo,
la retropropagazione, fu reso celebre nel 1986 da Rumelhart, Hinton e Williams
{cite}`rumelhart1986learning`, e l'idea è ancora più vecchia[^backprop-storia].
Se l'algoritmo esisteva da decenni, perché il deep learning è esploso solo dopo
il 2012? La ragione è che [servivano tre condizioni, tutte
insieme]{.pt-matita}: dati, potenza di calcolo e algoritmi maturi.

Il momento che è diventato il simbolo di questa esplosione è l'autunno del
2012, con la gara ImageNet, già incontrata nel
{doc}`capitolo sulle GPU </GPU/overview>`. La gara propone più di un milione di
fotografie e mille categorie: per ogni fotografia un programma deve indicare a
quale categoria appartiene ciò che vi compare. Ogni anno si compila una
classifica dei programmi che ci riescono meglio. Quell'anno, con un margine mai
visto prima, vince AlexNet, una rete profonda che prende il nome dal primo dei
suoi autori, Alex Krizhevsky. L'apertura della
{doc}`sezione sulle prestazioni </PyTorch/prestazioni>` racconta su quale
hardware fu eseguita.

`````{tab} Elementare

Per accendere un fuoco servono la legna, l'aria e una scintilla: se manca anche
una sola delle tre, il fuoco non si accende. Al deep learning è successo lo
stesso: l'idea esisteva da decenni, eppure il fuoco è rimasto a lungo spento.

La legna sono i dati: milioni di fotografie etichettate, cioè fotografie
accanto alle quali qualcuno ha scritto, a mano, che cosa vi compare. Ne servono
milioni perché AlexNet aveva sessanta milioni di numeri da regolare, e a
regolarli sono le fotografie, una dopo l'altra. Prima di Internet una catasta
così grande non esisteva, perché descrivere a una a una milioni di immagini era
un lavoro fuori dalla portata di chiunque.

L'aria è la potenza di calcolo. Le schede grafiche (GPU) sono nate per i
videogiochi, e sono adatte anche alle reti. Un videogioco, infatti, richiede la
stessa moltiplicazione su un milione di punti dello schermo nello stesso
istante, e una rete la richiede su milioni di pesi: in entrambi i casi la
scheda esegue tutte le moltiplicazioni insieme.

La scintilla sono gli algoritmi. Anche su legna buona una scintilla può
spegnersi, ed è ciò che succedeva alle reti profonde, che non riuscivano a
imparare. A farla attecchire sono stati tre accorgimenti, ciascuno dei quali
affronta un ostacolo preciso.

Il primo ostacolo riguarda la funzione che ogni neurone applica al risultato
dei suoi calcoli. In passato questa funzione era la sigmoide, una curva a forma
di S. Oltre un certo punto la curva diventa piatta: che entri un numero grande
o un numero grandissimo, esce quasi lo stesso valore, e la rete non si accorge
della differenza. Il danno maggiore, però, si vede nel percorso di ritorno,
quando la correzione dei numeri della rete risale dall'ultimo strato verso il
primo. A ogni strato la correzione viene moltiplicata per la pendenza di quella
curva, che nella parte piatta è quasi zero. Moltiplicata tante volte per un
numero piccolo, la correzione si riduce, e ai primi strati non arriva quasi
niente. Anche nel punto in cui è più ripida, del resto, la pendenza della
sigmoide non supera un quarto: dopo cinque strati, moltiplicando ogni volta per
un quarto, della correzione resta meno di un millesimo.

Il rimedio è lo sportello già incontrato nella
{doc}`sezione sulle funzioni di attivazione
</RetiNeurali/funzioni-attivazione>`: lascia passare i numeri positivi così
come sono e trasforma i negativi in zero. Se entra 5 esce 5, se entra $-3$
esce 0. Questa funzione si chiama ReLU. Dal lato aperto dello sportello la
pendenza vale sempre 1, quindi la correzione passa intera.

Il secondo ostacolo è che la rete impara a memoria le fotografie
dell'addestramento. Sembrerebbe un pregio, ma è il modo più sicuro di fallire:
chi ripete a memoria i compiti dell'anno scorso va benissimo su quelli e male
sul compito di domani, che è l'unico che conta. Il rimedio consiste nello
spegnere a caso una parte dei neuroni a ogni passata sulle fotografie. Poiché
alla passata successiva un neurone può mancare, gli altri non possono fare
affidamento soltanto su di lui, e ciò che la rete ha imparato si distribuisce
fra molti neuroni invece di concentrarsi in un punto solo. Questa tecnica si
chiama **dropout**.

Il terzo ostacolo è che le fotografie etichettate, per quante siano, restano
poche rispetto ai sessanta milioni di numeri da regolare. Per rimediare si
ritagliano e si specchiano quelle che già ci sono: da ogni fotografia se ne
ottengono molte, senza doverne etichettare altre. Il procedimento prende il
nome di **data augmentation**.

Nel 2012, per la prima volta, la legna, l'aria e la scintilla ci sono tutte
insieme, e il fuoco si accende.

`````

`````{tab} Superiore

Nel 2009 il gruppo di Fei-Fei Li pubblica ImageNet, un dataset di milioni di
immagini etichettate da persone {cite}`deng2009imagenet`. La competizione
annuale basata su questo dataset, la **ILSVRC**, ne usa un sottoinsieme: circa
1,2 milioni di immagini di addestramento, distribuite su 1000 categorie
{cite}`russakovsky2015imagenet`.

Nel 2012 AlexNet (Krizhevsky, Sutskever, Hinton) vince la ILSVRC e porta
l'errore *top-5* dal 26,2% del miglior metodo classico al 15,3%
{cite}`krizhevsky2012imagenet`. Si noti che il 15,3% è il risultato presentato
alla gara, ottenuto come media delle predizioni di sette reti. La singola rete
descritta nell'articolo ha un errore del 18,2% sull'insieme di validazione
(per la rete singola l'articolo non riporta il risultato sul test); anche con
questo valore, tuttavia, il miglioramento è senza precedenti.

Nel caso di AlexNet le tre condizioni si presentano così:

- Dati: un dataset abbastanza grande da addestrare una rete con circa 60
  milioni di parametri senza un overfitting catastrofico.
- Calcolo: un'implementazione della convoluzione su GPU, scritta appositamente
  e molto ottimizzata, con la rete divisa fra due schede perché una sola non
  può contenerla.
- Algoritmi: la funzione di attivazione ReLU, $g(x)=\max(0,x)$, che non satura
  per gli ingressi positivi (l'articolo la sceglie perché rende più rapido
  l'addestramento, e la stessa proprietà attenua il *vanishing gradient*); il
  *dropout* come regolarizzazione; la *data augmentation*.

Nessuna di queste idee era nuova in senso stretto; nuova era la loro
combinazione, alla scala giusta.

`````

## Profondo, non solo largo

Finora abbiamo dato per scontato che sovrapporre molti strati sia utile. Esiste
però un risultato matematico che sembra affermare il contrario.

Si tratta del **teorema di approssimazione universale**, già incontrato nella
{doc}`sezione sulle funzioni di attivazione
</RetiNeurali/funzioni-attivazione>`. Il teorema afferma che basta *un solo*
strato intermedio fra l'ingresso e l'uscita, detto strato nascosto. Purché
questo strato sia abbastanza largo, cioè abbia abbastanza neuroni, la rete può
approssimare con la precisione desiderata qualunque regola che leghi ingressi
e uscite senza salti bruschi.[^universalita]

Il teorema vale a una condizione essenziale: la funzione di attivazione
(quella che ogni neurone applica al proprio risultato) non deve essere un
*polinomio*, cioè una somma di potenze come $3x^2-x+5$. Se l'attivazione fosse
l'elevamento al quadrato, ad esempio, ogni neurone produrrebbe una parabola.
Una somma di parabole, per quante se ne affianchino, resta una parabola, perché
la somma di polinomi di grado due è un polinomio di grado al più due. Allargare
la rete, quindi, aggiunge addendi ma non aumenta il grado. È il limite già
misurato nel capitolo sulle reti neurali, dove da un certo punto in poi
aggiungere neuroni non serviva più.

La ReLU, l'attivazione che azzera i numeri negativi e lascia passare i
positivi, non ha questo limite, perché non è una somma di potenze. Il suo
grafico ha uno spigolo, nel punto in cui smette di azzerare e comincia a
lasciar passare, mentre nessuna potenza, e nessuna somma di potenze, forma un
angolo.

Se però una rete "piatta" e larga può già approssimare qualunque regola di
questo tipo, a che cosa serve sovrapporre molti strati?

`````{tab} Elementare

Il teorema dice che *in teoria* un solo strato basta. Dietro l'espressione "in
teoria", però, ci sono due difficoltà. La prima riguarda le dimensioni: quel
singolo strato potrebbe aver bisogno di un numero di neuroni enorme, tanto
grande da non essere realizzabile in pratica.

La seconda difficoltà sta nel verbo che il teorema usa, "esiste". Il teorema
garantisce che una rete adatta esista, ma non che qualcuno sappia trovarla. A
cercarla è l'addestramento, che parte da numeri scelti a caso e li corregge un
poco alla volta guardando gli esempi. Sapere che il traguardo esiste non dice
in quale direzione muoversi per raggiungerlo, né quante fotografie bisognerà
guardare prima di arrivarci.

Il numero enorme di neuroni ha una ragione precisa: alla rete piatta manca la
possibilità di costruire sul lavoro già fatto. In una rete a un solo strato,
infatti, ogni neurone guarda i pixel grezzi e nient'altro. Nessun neurone può
prendere una forma che un altro ha già trovato e combinarla con una seconda.

Un occhio, ad esempio, va descritto ogni volta a partire dai pixel, e le
combinazioni di pixel che formano un occhio sono innumerevoli: cambiano la
luce, l'inclinazione, la grandezza, e ogni variante va descritta da capo.

Con più strati, invece, il secondo strato lavora su ciò che ha trovato il
primo, e il terzo su ciò che ha trovato il secondo. È la differenza fra due
ricette. La prima è scritta tutta a passi elementari: "prendi la farina, prendi
l'uovo, prendi il burro". L'altra a un certo punto dice "prepara la
besciamella", e dà così per già fatta una parte del lavoro: [la seconda ricetta
arriva allo stesso piatto con molte parole in meno]{.pt-matita}.

`````

`````{tab} Superiore

Sia $g$ una funzione di attivazione continua e non polinomiale. L'ipotesi è
essenziale: la soddisfano la sigmoide e la ReLU {cite}`leshno1993multilayer`,
mentre una $g$ polinomiale produrrebbe soltanto polinomi. Sotto questa ipotesi
il teorema garantisce che, per ogni funzione continua
$f:[0,1]^n\to\mathbb{R}$ e per ogni $\varepsilon>0$, esiste una rete a un solo
strato nascosto

$$
F_N(\mathbf{x}) = \sum_{i=1}^{N} v_i\,g\big(\mathbf{w}_i^\top \mathbf{x} + b_i\big)
\qquad\text{tale che}\qquad
\sup_{\mathbf{x} \in [0,1]^n}\,\lvert f(\mathbf{x}) - F_N(\mathbf{x})\rvert < \varepsilon ,
$$

dove $\mathbf{x} \in [0,1]^n$ è il singolo esempio in ingresso (un vettore,
non una matrice di dati), $N$ il numero di neuroni nascosti,
$\mathbf{w}_i \in \mathbb{R}^n$ il vettore dei pesi del neurone $i$-esimo,
$b_i$ il suo bias e $v_i$ il peso con cui contribuisce all'uscita.

Sul quantificatore "esiste" valgono le due avvertenze già formulate nella
{doc}`panoramica sulle reti neurali </RetiNeurali/overview>`, che qui contano
più che altrove. La prima è che il teorema è un risultato di **esistenza**,
cioè di densità: afferma che la rete esiste, ma non che la discesa del
gradiente la trovi, né quanti esempi servano per apprenderla. La seconda è che
il teorema non limita $N$, che dipende dalla classe di funzioni da
approssimare.

Per le classi di funzioni definite dalla sola regolarità (derivate limitate
fino a un certo ordine), $N$ cresce esponenzialmente con la dimensione
dell'ingresso. È la maledizione della dimensionalità, che non riguarda le reti
in particolare: colpisce ogni metodo i cui parametri dipendano con continuità
dalla funzione {cite}`devore1989optimal`. Per la classe di Barron, definita da
una condizione sulla trasformata di Fourier, l'errore quadratico decresce
invece come $O(C_f^2/N)$ {cite}`barron1993universal`. In questo caso
l'esponente di $N$ non dipende dalla dimensione; ne dipende però la costante
$C_f$, che può crescere con essa. In definitiva, la crescita esponenziale è una
proprietà della classe di funzioni, non delle reti a uno strato in quanto tali.

Per la profondità, invece, esistono separazioni nette e dimostrate. Per ogni
intero $k$ esistono reti ReLU con $\Theta(k^3)$ strati e $\Theta(1)$ neuroni
per strato che nessuna rete con $O(k)$ strati e meno di $\Omega(2^k)$ neuroni
approssima oltre una soglia fissata. Più precisamente, siano $f$ la funzione
calcolata dalla rete profonda e $F$ quella calcolata dalla rete meno profonda:
l'errore medio sul cubo, $\int_{[0,1]^n}\lvert f-F\rvert\,d\mathbf{x}$, resta
almeno $1/64$ {cite}`telgarsky2016benefits`. Si tratta di una separazione a
errore fissato, e non a errore piccolo a piacere. Vale inoltre fra due
profondità qualunque, l'una cubica nell'altra, e non soltanto fra uno strato e
molti.

Eldan e Shamir costruiscono una funzione che una rete con due strati nascosti
rappresenta con un numero di neuroni polinomiale nella dimensione
dell'ingresso. Una rete con un solo strato nascosto non riesce ad approssimarla
oltre una certa soglia, a meno di essere esponenzialmente larga
{cite}`eldan2016power`. Montúfar e colleghi mostrano che il numero di regioni
lineari che una rete ReLU può generare cresce esponenzialmente con la
profondità e solo polinomialmente con la larghezza
{cite}`montufar2014number`. Per queste famiglie di funzioni, quindi, [la
profondità dà un'efficienza espressiva che la larghezza non dà]{.pt-matita}:
comporre trasformazioni richiede meno neuroni che allargarne una sola.

`````

## Quante regioni taglia una rete

Che la profondità arrivi allo stesso risultato con molti meno neuroni è, per il
momento, soltanto un'affermazione. Con la ReLU il calcolo che la sostiene si
può fare a mano. Il grafico di una ReLU è fatto di due tratti rettilinei, e
anche la funzione calcolata da una rete di ReLU è fatta di tratti rettilinei:
per questo si dice **lineare a tratti**. Lo spazio degli ingressi è quindi
diviso in zone, dette **regioni lineari**, e all'interno di ciascuna la rete è
una funzione affine, cioè una funzione lineare più una costante. Il grafico di
una funzione affine è una retta se l'ingresso è uno solo, un piano se gli
ingressi sono due, e l'analogo del piano in più dimensioni, l'iperpiano, se
sono di più.

All'interno di una regione la rete non curva: tutta la sua capacità di curvare
dipende dal numero e dalla disposizione delle regioni. Contarle è quindi un
modo di misurare quanto può essere complicata la funzione che la rete calcola.
Il confronto ha senso a parità di parametri: ci chiediamo quante regioni
ottiene una rete che dispone di un dato numero di parametri, a seconda che li
impieghi in larghezza oppure in profondità.

`````{tab} Elementare

Hai una striscia di carta lunga e dritta, e devi dividerla in pezzi con un paio
di forbici. Ogni taglio attraversa la striscia in un punto solo, e la divide in
quel punto. Il taglio dev'essere netto, perché sono i tagli a creare i pezzi:
una lama che si limitasse a incurvare la carta, senza reciderla, non ne
staccherebbe nessuno.

Con dieci tagli ottieni undici pezzi, con cento tagli ne ottieni centouno. Per
ogni pezzo in più serve un taglio in più, e non c'è modo di fare meglio, perché
la striscia è distesa e ogni taglio la divide in un punto solo.

C'è poi un secondo modo di procedere: prima di tagliare, pieghi la striscia a
fisarmonica. Con dieci pieghe la carta si sovrappone in undici spessori. Un
solo taglio attraversa tutti gli undici spessori insieme, e quando riapri la
striscia quel taglio l'ha divisa in undici punti invece che in uno. Dieci tagli
su una striscia piegata così fanno quindi il lavoro di centodieci tagli su una
striscia distesa. Se pieghi ancora, ogni taglio vale ancora di più.

Nella rete, un taglio corrisponde a un neurone: lo spigolo della sua ReLU
divide in un punto la linea degli ingressi. La fisarmonica corrisponde invece a
uno strato intero messo sotto un altro: lo strato sotto piega la linea degli
ingressi, e i neuroni dello strato sopra la tagliano quando è già piegata.

Anche piegare, però, ha un costo, e il confronto va fatto tenendone conto. Un
taglio in più è un neurone in più, che ha pochi numeri da regolare. Uno strato
in più ne ha molti di più, perché ognuno dei suoi dieci neuroni deve avere un
peso per ciascuno dei dieci neuroni dello strato sotto: i numeri da regolare
sono dieci per dieci, e non dieci. La domanda diventa quindi se sia meglio
usare i numeri a disposizione per fare tagli o per fare pieghe. La risposta è
che, a parità di numeri da regolare, le pieghe danno molti più pezzi dei tagli.

Il risultato, tuttavia, promette meno di quanto sembri. Il numero di pezzi
promesso dalle pieghe è un massimo, che si raggiunge solo piegando alla
perfezione: se le pieghe sono fatte male, due tagli cadono nello stesso punto e
i pezzi sono di meno. I pezzi nati da una piega, poi, sono copie l'uno
dell'altro, perché vengono dallo stesso taglio passato attraverso più spessori.
Su una striscia distesa, al contrario, i tagli sono indipendenti: i pezzi sono
pochi, ma puoi mettere ogni taglio dove vuoi.

Inoltre, un milione di pezzi non garantisce che la forma ritagliata sia quella
giusta: se serve una curva liscia, i pezzi sono utili solo quando cadono dove
servono, e il loro numero non dice niente su questo.

In questo esempio la carta è una striscia perché l'ingresso della rete è uno
solo. Quando gli ingressi sono più di uno la carta diventa un foglio: contare i
pezzi diventa molto più difficile, e il vantaggio delle pieghe cresce ancora.

`````

`````{tab} Superiore

Con un solo ingresso e una sola uscita la derivazione è elementare.
Consideriamo una rete con uno strato nascosto di $D$ unità ReLU. Per ogni unità
esiste un punto in cui la sua pre-attivazione cambia segno, e a quel punto
corrisponde uno spigolo sulla retta d'ingresso. Al massimo $D$ spigoli distinti
dividono la retta in

$$
R_1 = D + 1
$$

tratti, su ciascuno dei quali la rete è affine. I parametri sono $D$ pesi
d'ingresso, $D$ bias, $D$ pesi d'uscita e un bias finale, per un totale di
$3D+1$. Ne segue che il numero di regioni cresce linearmente con il numero di
parametri.

Con $K$ strati da $D$ unità ciascuno il ragionamento si ripete per induzione.
Consideriamo una regione già formata dai primi $k-1$ strati: al suo interno
ogni pre-attivazione dello strato $k$ è affine in $x$. Ciascuna delle $D$ unità
dello strato vi aggiunge quindi al più uno spigolo, e la regione si divide in
al più $D+1$ sottoregioni. Di conseguenza

$$
R_K \le (D+1)^K ,
\qquad
P_K = 3D + 1 + (K-1)\,D\,(D+1) ,
$$

dove $P_K$ è il numero di parametri (per $K=1$ la seconda formula restituisce
$3D+1$, come dev'essere). Le due quantità sono conteggi puri, adimensionali, e
si confrontano solo a parità di $P$. In particolare, fissata la profondità $K$,
$D$ cresce come $\sqrt{P/(K-1)}$ e il numero di regioni come $P^{K/2}$. Le
regioni crescono quindi polinomialmente nel numero di parametri, con un grado
che aumenta con la profondità, mentre per la rete piatta il grado è uno.

Il risultato va letto con quattro avvertenze, ciascuna delle quali limita ciò
che se ne può concludere. La prima è che il risultato presuppone un'attivazione
ReLU, o comunque lineare a tratti con un solo spigolo: con la sigmoide la rete
non è lineare a tratti, e le regioni non esistono. La seconda è che l'ingresso
ha una sola dimensione. Con $D_i$ ingressi il calcolo si complica, e Montúfar e
colleghi affrontano il problema nel verso opposto: invece di un limite
superiore dimostrano un limite inferiore, costruendo reti (di larghezza
$D \ge D_i$) che generano almeno
$\Omega\big((D/D_i)^{(K-1)D_i} D^{D_i}\big)$ regioni
{cite}`montufar2014number`. Il confronto fra profondità e larghezza va nello
stesso verso, e il divario è più ampio.

La terza è che $(D+1)^K$ è un massimo. Con ingresso scalare e almeno tre unità
per strato una costruzione a ripiegamento lo raggiunge esattamente
{cite}`serra2018bounding`; una rete addestrata, però, non vi si avvicina
affatto.

La quarta, che è la più importante, è che il numero di regioni misura
l’**espressività** della rete, cioè quali funzioni la rete può rappresentare.
Non dice nulla su quale di queste funzioni la discesa del gradiente troverà, né
su come la rete si comporterà sui dati nuovi. Le regioni di una rete profonda,
inoltre, sono legate da dipendenze e simmetrie (sono, letteralmente, copie
ripiegate le une delle altre). Un numero elevato di regioni non equivale quindi
ad altrettanta libertà, e non equivale in nessun modo a una migliore
generalizzazione. La doppia discesa della
{doc}`sezione su overfitting e validazione
</MachineLearning/overfitting-validazione>` mostra quanto poco espressività e
generalizzazione siano legate: una rete con più parametri che esempi
generalizza meglio una volta superato il punto in cui riesce a memorizzarli
tutti.

`````

Vediamo ora il confronto con numeri concreti, nel caso di un ingresso e di
un'uscita. Contiamo prima i parametri di una piccola rete profonda, con $K$
strati nascosti da $D$ neuroni ciascuno. Cerchiamo poi quanti neuroni deve
avere una rete con un solo strato nascosto per avere almeno altrettanti
parametri.

```python
# Un ingresso, un'uscita, K strati nascosti da D neuroni ReLU ciascuno.
def parametri(D, K):
    return 3 * D + 1 + (K - 1) * D * (D + 1)

def regioni(D, K):        # quante ne puo' fare al massimo
    return (D + 1) ** K

bilancio = parametri(10, 5)
print(f"profonda: K=5, D=10 -> {bilancio} parametri, {regioni(10, 5)} regioni")

# La rete a uno strato piu' piccola che quel bilancio se lo puo' permettere.
D = next(d for d in range(1, 10_000) if parametri(d, 1) >= bilancio)
print(f"piatta:   K=1, D={D} -> {parametri(D, 1)} parametri, "
      f"{regioni(D, 1)} regioni")
print(f"rapporto: {regioni(10, 5) / regioni(D, 1):.0f} volte")
```

```text
profonda: K=5, D=10 -> 471 parametri, 161051 regioni
piatta:   K=1, D=157 -> 472 parametri, 158 regioni
rapporto: 1019 volte
```

Una rete con cinque strati da dieci neuroni ha $471$ parametri e può generare
al più $161\,051$ regioni, cioè $11^5$. Ogni strato da dieci neuroni
moltiplica infatti il numero di regioni al più per undici, perché dieci spigoli
dividono una linea in undici tratti. [La rete a un solo strato con lo stesso
numero di parametri, anzi con uno in più, ne genera al più $158$, mille volte
meno]{.pt-matita}.

I due numeri sono dei massimi, ed entrambi si possono raggiungere. La rete
piatta ottiene le sue $158$ regioni quando i suoi $157$ spigoli cadono in punti
diversi; la rete profonda ottiene le sue con pesi costruiti appositamente, che
ripiegano la retta d'ingresso. Tutti e due i numeri riguardano le funzioni che
una rete può rappresentare, e non quelle che imparerà.

## La pila, in codice

La gerarchia che va dai bordi agli oggetti si riconosce anche nel codice. Una
piccola rete convoluzionale scritta in {doc}`PyTorch </PyTorch/overview>` è,
alla lettera, una pila di strati, e ogni strato guarda una porzione d'immagine
più ampia di quella del precedente. La {doc}`sezione sulle reti convoluzionali
</DeepLearning/reti-convoluzionali>` spiega che cosa fa ciascuno di questi
strati: per ora basta la forma della pila.

```python
from torch import nn

# in ingresso: un gruppo di immagini a colori, alte e larghe 128 pixel
model = nn.Sequential(
    nn.Conv2d(3, 32, 3), nn.ReLU(),    # vede 3x3 pixel: bordi, linee
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3), nn.ReLU(),   # vede 8x8 pixel: angoli, trame
    nn.MaxPool2d(2),
    nn.Conv2d(64, 128, 3), nn.ReLU(),  # vede 18x18 pixel: parti, non oggetti
    nn.AdaptiveAvgPool2d(1),           # media di ogni mappa
    nn.Flatten(),
    nn.Linear(128, 10),                # la classe finale (un punteggio per classe)
)
```

Dei tre numeri fra parentesi in `nn.Conv2d(3, 32, 3)`, il primo è il numero
di *canali* in ingresso: sono 3, cioè il rosso, il verde e il blu, tre griglie
di numeri grandi quanto l'immagine. Il secondo è il numero di filtri da
applicare, 32, che è anche il numero di canali in uscita. Il terzo è il lato
della finestra che ogni filtro guarda di volta in volta: vale 3, cioè la
finestra misura 3 per 3 pixel.

Ogni filtro produce una nuova griglia, detta **feature map**, che indica punto
per punto dove, nell'immagine, il filtro ha trovato ciò che cerca. La riga
`nn.AdaptiveAvgPool2d(1)` riduce ciascuna feature map a un solo numero, la sua
media. L'ultima riga, infine, produce dieci numeri, uno per classe. Questi
numeri si chiamano logit e sono punteggi grezzi: la classe scelta è quella con
il punteggio più alto.

Ogni `nn.Conv2d` successivo lavora sulle feature map prodotte dal precedente, e
guarda una porzione d'immagine più ampia. In particolare, un neurone del primo
strato vede 3 pixel per 3, uno del secondo ne vede 8 per 8, uno del terzo 18
per 18. La porzione cresce perché ogni finestra raccoglie finestre dello strato
precedente, già ampie a loro volta, e perché ogni pooling (le righe
`nn.MaxPool2d(2)`) dimezza il lato della griglia su cui lavora lo strato
successivo. È su questa crescita che l'addestramento costruisce la gerarchia
della {numref}`fig-gerarchia-feature`, dai bordi alle parti.

Su un'immagine di 128 pixel di lato, però, una finestra di diciotto pixel non
basta a contenere un oggetto intero, e i filtri di una rete appena costruita
sono ancora casuali. La pila, quindi, ha la forma della gerarchia ma non ne ha
ancora il contenuto.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Nel machine learning classico è una persona a decidere quali caratteristiche
  dei dati contano, e a scriverle nel codice. Una rete profonda se le
  ricava dai dati grezzi.
- Le costruisce a strati, dal semplice al complesso: prima bordi e linee,
  poi pezzi riconoscibili (un occhio, una ruota), infine l'oggetto intero.
- Il deep learning non è esploso prima del 2012 perché servivano tre cose
  insieme, come la legna, l'aria e la scintilla per il fuoco. Erano,
  nell'ordine, milioni di fotografie etichettate, schede grafiche veloci e tre
  accorgimenti (la ReLU al posto della curva a S, lo spegnimento di neuroni a
  caso, la moltiplicazione delle foto con ritagli e specchiature). Nel 2012
  c'erano tutte e tre, e AlexNet vinse la gara di ImageNet.
- In teoria basterebbe uno strato solo, purché enorme: il teorema, però, dice
  che una rete così *esiste*, non che l'addestramento sappia trovarla. Per
  certe funzioni, invece, la profondità arriva allo stesso risultato con molti
  meno neuroni, perché ogni strato può costruire sul lavoro del precedente
  invece di descrivere ogni forma a partire dai pixel.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Il deep learning apprende le feature dai dati grezzi, mentre il machine
  learning classico richiede che siano progettate a mano.
- Le rappresentazioni sono gerarchiche: bordi → texture e parti → oggetti,
  un livello di astrazione per strato.
- Il deep learning è esploso dopo il 2012 (ImageNet, AlexNet) grazie alla
  combinazione di dati, GPU e algoritmi, non a una singola idea nuova.
- Una rete larga e piatta è universale in teoria, purché l'attivazione non sia
  polinomiale; l'universalità, però, garantisce l'esistenza della rete e non la
  possibilità di apprenderla. Esistono inoltre famiglie di funzioni che una
  rete profonda rappresenta con un numero polinomiale di neuroni, mentre una
  rete meno profonda le approssima, a errore fissato, solo con un numero
  esponenziale di neuroni. È una separazione dimostrata su famiglie costruite,
  non una garanzia per ogni funzione.
```
`````

[^backprop-storia]: Il calcolo che sta sotto la retropropagazione era già noto
    ai matematici dal 1970, quando Seppo Linnainmaa lo descrisse in tutta
    generalità: è quello che oggi si chiama *differenziazione automatica in
    modalità inversa*. Consiste nel partire dall'errore in fondo alla rete e
    risalire all'indietro, strato per strato, per sapere quanto ha contribuito
    ciascun peso (cioè ciascuno dei numeri regolabili della rete). Paul Werbos
    ne propose l'uso per le reti neurali nella tesi di dottorato del 1974 e la
    applicò a una rete in un lavoro del 1982, e a metà anni Ottanta fu
    riscoperta in modo indipendente da LeCun e da Parker. Il merito del 1986 è
    averla mostrata al mondo, con esperimenti convincenti, nel posto giusto: un
    articolo su *Nature*.

[^universalita]: Il teorema arriva in tre tempi. Cybenko lo dimostra nel 1989
    {cite}`cybenko1989approximation` per le attivazioni a forma di S, cioè per
    quelle curve che schiacciano i numeri in un intervallo stretto e che si
    chiamano *sigmoidi*; Hornik lo estende nel 1991
    {cite}`hornik1991approximation` a tutte quelle che restano confinate fra
    due valori senza essere costanti; la forma generale, quella che copre anche
    la ReLU, arriva nel 1993 con Leshno e colleghi
    {cite}`leshno1993multilayer`.
