---
titolo_ricerca: "S4 e HiPPO: dai sistemi dinamici al linguaggio"
descrizione: "Dalla formulazione di Kálmán del 1960 a S4: dal tempo continuo a
  quello discreto, ricorrenza e convoluzione, HiPPO e le tappe verso il
  linguaggio."
---
# Dai sistemi dinamici a S4

Nel 1960 l'ingegnere ungherese-americano Rudolf Kálmán pubblicò la formulazione
che l'ingegneria avrebbe adottato per descrivere un sistema che evolve nel
tempo. In questa formulazione il sistema ha poche variabili che non si
osservano direttamente e che, nel loro insieme, formano lo stato: riassumono
ciò che del passato serve a prevedere il futuro. Dello stato si osserva
soltanto una misura disturbata da errori, detta *rumorosa*. Questa descrizione
prende il nome di *rappresentazione in spazio degli stati*. Il filtro che porta
il nome di Kálmán, quello usato per le capsule Apollo {cite}`mcgee1985kalman`,
stima lo stato a partire dalle misure rumorose; nel caso di un veicolo, lo
stato è formato dalla posizione e dalla velocità. Il ciclo di previsione e
correzione su cui il filtro si basa era stato formulato anche da altri prima di
Kálmán, come racconta la
{doc}`sezione sui modelli classici delle serie temporali
</SerieTemporali/componenti-e-classici>`. Si tratta di un'idea nata nella
teoria del controllo e nell'elaborazione dei segnali, lontana dal linguaggio
naturale.

Mezzo secolo dopo, la stessa idea ha aperto una seconda strada verso
l'obiettivo del {doc}`capitolo sull'attenzione lineare
</AttenzioneLineare/overview>`. L'obiettivo è un modello di sequenze che si
addestra in parallelo, come un Transformer, e che durante la generazione
impiega per ogni parola sempre lo stesso tempo e la stessa memoria, come una
rete ricorrente. L'attenzione lineare partiva dall'attenzione e ne toglieva la
parte più costosa, fino a ottenere una memoria di dimensione fissa aggiornata
parola per parola. Gli *state space model* partono invece da un sistema
dinamico continuo, e arrivano a un modello dello stesso tipo. Le due strade si
incontrano in un punto preciso, descritto nella {doc}`sezione sulla dualità
</StateSpaceModel/dualita-e-mamba-2-3>`.

## Un sistema che evolve nel tempo

Il sistema da cui si parte è lineare, evolve in tempo continuo e ha un solo
ingresso. Un segnale d'ingresso $u(t)$ entra nel sistema, uno stato
$\mathbf{h}(t)$ ne riassume la storia istante per istante e un segnale d'uscita
$y(t)$ ne esce. Lo descrivono due equazioni. La prima lega lo stato alla sua
velocità di variazione, cioè alla derivata incontrata nella {doc}`sezione su
analisi e ottimizzazione </Matematica/analisi-ottimizzazione>`. Noti lo stato e
l'ingresso in un certo istante, questa equazione dice quanto in fretta lo stato
cambia in quell'istante. Un'equazione che lega una grandezza alla propria
derivata si chiama **equazione differenziale**. La seconda equazione non
contiene derivate, e ricava l'uscita dallo stato. Nelle due equazioni compaiono
tre matrici, che sono le tre regole del sistema: come lo stato evolve in
assenza di ingresso, come l'ingresso entra nello stato e come dallo stato si
legge l'uscita.

`````{tab} Elementare

La vasca dei due litri al minuto contiene già tutti gli elementi del sistema.
Il *livello dell'acqua* è lo stato: riassume tutta la storia di quanto hai
aperto il rubinetto, e per questo non serve ricordarla minuto per minuto. Il
rubinetto è l'ingresso. Lo scarico è la dinamica interna: se smetti di versare
acqua, il livello cala da solo, un po’ alla volta. L'ago è l'uscita, e segna un
valore che dipende dal livello.

Si potrebbe aggiungere un secondo ago, collegato direttamente alla manopola del
rubinetto, che segnerebbe quanto è aperto il rubinetto in quell'istante, senza
memoria e senza ritardo. Sarebbe una scorciatoia dall'ingresso alla lettura, e
la si mette da parte, perché la parte interessante del sistema è quella che
passa per la vasca.

A rubinetto chiuso, la velocità con cui il livello scende dipende da quanto è
aperto lo scarico. Con lo scarico largo la vasca dimentica in un minuto; con lo
scarico stretto ricorda per un'ora; con lo scarico tappato non dimentica più
niente, perché tutta l'acqua che hai versato resta nella vasca. Calare, però,
non è l'unico comportamento possibile. Se spingi l'acqua verso un'estremità
della vasca, l'acqua ondeggia avanti e indietro per qualche secondo prima di
fermarsi. Esistono poi sistemi che crescono da soli, come un microfono
avvicinato troppo alla cassa che lo amplifica: il fischio aumenta finché
qualcuno non allontana il microfono. Lasciato a sé stesso, dunque, un sistema
di questo tipo cala, ondeggia o cresce, e a deciderlo è la sua regola interna,
non chi lo alimenta.

Un'eco in una valle segue lo stesso schema: gridi (l'ingresso), il suono
rimbomba e si spegne gradualmente (lo stato che decade) e senti una versione
attenuata e ritardata del grido (l'uscita). In tutti questi casi [lo stato
è una fotografia compatta del passato]{.pt-matita}. Se conosci il livello
dell'acqua *adesso* e sai che cosa farai con il rubinetto *da adesso in poi*,
puoi prevedere il futuro senza ripercorrere tutta la storia.

`````

`````{tab} Superiore

Un sistema lineare a tempo continuo, a ingresso e uscita scalari, si scrive

$$
\mathbf{h}'(t) = \mathbf{A}\,\mathbf{h}(t) + \mathbf{B}\,u(t), \qquad y(t) = \mathbf{C}\,\mathbf{h}(t) + D\,u(t),
$$

dove $u(t)\in\mathbb{R}$ è l'ingresso, $y(t)\in\mathbb{R}$ l'uscita e
$\mathbf{h}(t)\in\mathbb{R}^{N}$ lo stato interno, di dimensione $N$. Le tre
matrici hanno ruoli distinti. La matrice $\mathbf{A}\in\mathbb{R}^{N\times N}$,
detta **dinamica interna**, governa l'evoluzione dello stato in assenza di
ingresso: gli autovalori di $\mathbf{A}$ stabiliscono se lo stato decade,
oscilla o esplode. La **matrice d'ingresso**
$\mathbf{B}\in\mathbb{R}^{N\times 1}$ determina come il segnale in arrivo entra
nello stato. La **matrice d'uscita**
$\mathbf{C}\in\mathbb{R}^{1\times N}$ legge lo stato e produce il segnale in
uscita. Il termine $D\,u(t)$ è un collegamento diretto dall'ingresso
all'uscita (una *skip connection*). Nei modelli che seguono questo termine si
tiene a parte, come una connessione residua, e ci si concentra sulla parte
dotata di memoria; per questo nella derivazione si pone spesso $D=0$.

Questa è la *rappresentazione in spazio degli stati* della teoria del
controllo, in cui [lo stato $\mathbf{h}(t)$ è, per costruzione, una statistica
sufficiente del passato]{.pt-matita}: noto l'ingresso da quell'istante in poi,
per prevedere l'evoluzione del sistema non serve altro. La derivata
$\mathbf{h}'(t)$ descrive come lo stato cambia istante per istante sotto
l'effetto di due contributi. Il primo è la dinamica propria del sistema, il
termine $\mathbf{A}\,\mathbf{h}$, che con autovalori a parte reale negativa
riporta lo stato verso lo zero; il secondo è l'azione dell'ingresso, il termine
$\mathbf{B}\,u$.

Sulla notazione si incrociano due tradizioni, che danno lettere diverse alle
stesse grandezze, e chi arriva dall'una rischia di leggere male le formule
dell'altra. La teoria del controllo chiama $\mathbf{x}$ lo stato e $u$
l'ingresso, e S4 ({cite}`gu2022s4`) scrive ancora il suo sistema con questa
convenzione: $\mathbf{x}'(t) = \mathbf{A}\,\mathbf{x}(t) + \mathbf{B}\,u(t)$.
La letteratura che tratta gli SSM come strati di una rete neurale rovescia la
convenzione e chiama $\mathbf{h}$ lo stato e $x$ l'ingresso, come fa Mamba
({cite}`gu2023mamba`) con
$\mathbf{h}'(t) = \mathbf{A}\,\mathbf{h}(t) + \mathbf{B}\,x(t)$; questa è la
forma che si è affermata.

La scelta ha una ragione precisa. Dentro una rete la lettera $x$ indica già il
dato che entra nello strato, e in un SSM quel dato è l'ingresso della
ricorrenza: uno stato chiamato $x$ avrebbe la stessa lettera del suo
ingresso, nella stessa equazione. Nel seguito si adotta la seconda
convenzione, che è anche quella con cui $\mathbf{h}$ indica lo stato nascosto
fin dalle reti ricorrenti. Della prima resta soltanto la $u(t)$ del sistema a
tempo continuo: dopo la discretizzazione, quando l'ingresso sarà diventato una
sequenza di campioni, la si chiamerà $x_t$.

`````

Nel sistema descritto fin qui il tempo è continuo e scorre senza interruzioni.
Una frase, invece, è
una sequenza di token, le parti in cui il testo viene suddiviso, e un
segnale audio è una sequenza di campioni: in entrambi i casi i dati sono
discreti, e ciascuno è un «passo» della sequenza. Per applicare il sistema a
una sequenza bisogna quindi prima tradurlo dal continuo al discreto.

## Dal continuo al discreto

Questo passaggio si chiama **discretizzazione**. Invece di seguire il
cambiamento istante per istante, il sistema avanza a salti di lunghezza fissa.
Indichiamo con $\Delta$ la durata di un salto (il tempo che passa fra una
misura e la successiva) e riscriviamo il sistema in modo che passi da uno stato
al successivo.

Esistono più modi di discretizzare, perché fra una misura e l'altra non si
osserva niente, e ogni regola ricostruisce l'intervallo con un'ipotesi
diversa. S4 e Mamba ne adottano due diverse, che non vanno confuse. S4 usa la
*trasformazione bilineare*, che stima con la regola del trapezio quanto lo
stato cala durante il salto in assenza di ingresso. Mamba usa invece lo
*zero-order hold* (in sigla ZOH), che tiene fermo l'ingresso per tutto il salto
e calcola quel calo esattamente, integrando il sistema.

`````{tab} Elementare

Discretizzare è come campionare un segnale continuo. Invece di seguire l'acqua
della vasca in ogni istante, ne misuri il livello a intervalli regolari, e ti
chiedi come passare da una misura alla successiva. Ogni misura è un passo della
sequenza (per un testo, una parola), e fra un passo e il successivo passano
$\Delta$ secondi. Le parole di un testo, però, non sono separate da secondi:
per loro $\Delta$ è un numero che il modello sceglie, e stabilisce quanto tempo
far trascorrere nella vasca fra una parola e la successiva.
Con $\Delta$ piccolo, fra un passo e l'altro lo scarico porta via poca acqua e
la memoria si allunga; con $\Delta$ grande, fra un passo e l'altro trascorre
molto tempo, e di quello che c'era prima resta poco. [È l'intervallo a decidere
quanto in fretta il sistema dimentica]{.pt-matita}, e
{doc}`Mamba </StateSpaceModel/mamba>` lo sceglierà di nuovo a ogni parola.

Le due regole sono due modi diversi di ricostruire che cosa accade *tra* un
passo e l'altro. Tutte e due tengono fermo il rubinetto per l'intero tratto,
all'apertura che ha nel momento della misura. Si distinguono nel modo di
trattare lo scarico, che porta via più acqua quando la vasca è piena e meno
man mano che il livello scende; inoltre l'acqua comincia a defluire appena è
entrata. Lo *zero-order hold*, la regola scelta da Mamba, tiene conto di tutto
questo, e dà il valore esatto dell'acqua che la vasca perde durante il tratto.
La trasformazione bilineare, la regola scelta da S4, stima lo scarico in modo
approssimato: prende la portata dello scarico all'inizio del tratto e quella
alla fine, e ne fa la media, cioè misura l'area di un **trapezio** al
posto di quella sotto la curva vera. In entrambi i casi si ottiene una regola
dello stesso tipo, da applicare passo dopo passo. Cambia l'errore che si
commette a ogni passo, e quell'errore, con il susseguirsi dei passi, si
accumula.

Mamba, però, semplifica una parte di quel calcolo. Per sapere quanta
dell'acqua entrata durante il tratto rimane nella vasca, calcola l'area di un
**rettangolo**: moltiplica l'apertura del rubinetto per la durata del tratto,
come se l'acqua non defluisse mentre entra. È la parte che Mamba-3, il modello
più recente della famiglia, calcolerà con i trapezi.

`````

`````{tab} Superiore

Discretizzare significa ricavare dalle matrici continue $\mathbf{A}$ e
$\mathbf{B}$, e dal passo $\Delta$, le matrici discrete $\bar{\mathbf{A}}$ e
$\bar{\mathbf{B}}$ tali che la ricorrenza
$\mathbf{h}_t = \bar{\mathbf{A}}\,\mathbf{h}_{t-1} + \bar{\mathbf{B}}\,x_t$
approssimi l'evoluzione continua; qui $x_t$ è l'ingresso campionato al passo
$t$.

Lo **zero-order hold** assume che l'ingresso resti costante all'interno di
ciascun intervallo $\Delta$, e integra il sistema su quell'intervallo in forma
chiusa:

$$
\bar{\mathbf{A}} = \exp(\Delta \mathbf{A}), \qquad
\bar{\mathbf{B}} = (\Delta \mathbf{A})^{-1}\big(\exp(\Delta \mathbf{A}) - \mathbf{I}\big)\,\Delta \mathbf{B} .
$$

Qui $\exp(\cdot)$ è l'esponenziale di matrice, non l'esponenziale calcolato
elemento per elemento. L'inversa $(\Delta \mathbf{A})^{-1}$ è solo apparente,
perché l'intera combinazione vale
$\Delta\,\varphi_1(\Delta \mathbf{A})\,\mathbf{B}$ con
$\varphi_1(z)=\sum_{k\ge 0} z^k/(k+1)!$, una serie definita anche quando
$\mathbf{A}$ è singolare. Ad esempio, per $\mathbf{A}$ diagonale con un
autovalore nullo la formula scritta con l'inversa non si può valutare, mentre
la serie sì. Nel codice si usa la serie, oppure `expm1(z)/z` con il
caso $z=0$ trattato a parte. Per $z=\Delta a$ piccolo, infatti, la differenza
$e^{z}-1$ calcolata come `exp(z) - 1` perde le cifre significative per
{doc}`cancellazione </Matematica/analisi-numerica>`.

Se $\mathbf{A}$ è diagonale, ogni suo autovalore $a$ si discretizza
indipendentemente dagli altri: $\bar{a} = e^{\Delta a}$ e
$\bar{b} = \frac{e^{\Delta a}-1}{a}\,b$. La seconda espressione è ben definita
anche nel limite $a\to 0$, dove vale $\Delta b$, perché $\varphi_1(0)=1$.
Questa è la scelta di Mamba, con una precisazione. Lo ZOH vale per la
transizione, $\bar{\mathbf{A}} = \exp(\Delta \mathbf{A})$. Per il termine
d'ingresso l'implementazione adotta la semplificazione al prim'ordine (il
metodo di Eulero) $\bar{\mathbf{B}} = \Delta \mathbf{B}$, benché l'articolo di
Mamba dichiari lo ZOH anche lì. La semplificazione è il troncamento dello ZOH
per $\Delta$ piccolo {cite}`lahoti2026mamba3`, e si ritrova nel codice della
{doc}`sezione su Mamba </StateSpaceModel/mamba>`.

La **trasformazione bilineare** sostituisce invece l'esponenziale con la sua
approssimante razionale $[1/1]$, $e^{z} \approx (1+z/2)/(1-z/2)$, che
corrisponde alla regola del trapezio ed è accurata al second'ordine (l'errore
locale è $O(\Delta^3)$). Si ottiene così

$$
\bar{\mathbf{A}} = \Big(\mathbf{I} - \tfrac{\Delta}{2}\mathbf{A}\Big)^{-1}\Big(\mathbf{I} + \tfrac{\Delta}{2}\mathbf{A}\Big),
\qquad
\bar{\mathbf{B}} = \Big(\mathbf{I} - \tfrac{\Delta}{2}\mathbf{A}\Big)^{-1}\Delta \mathbf{B} .
$$

Questa è la scelta di S4 {cite}`gu2022s4`. Fra i suoi successori diagonali,
DSS e S5 usano lo ZOH, mentre S4D ammette tutte e due le regole
{cite}`gu2022s4d`. Con l'una e con l'altra la matrice $\mathbf{C}$ resta
invariata ($\bar{\mathbf{C}}=\mathbf{C}$), e i parametri effettivi del modello
sono la quaterna $(\Delta, \mathbf{A}, \mathbf{B}, \mathbf{C})$: le matrici
continue più il passo, da cui si ricavano le matrici discrete. [Il
passo $\Delta$ ha un ruolo decisivo: fissa la *scala temporale* del sistema,
cioè quanto in fretta lo stato dimentica]{.pt-matita}.

Le ablazioni dicono invece quanto conti la scelta della regola. Nel caso LTI,
con parametri costanti nel tempo, conta poco: in S4D lo ZOH e la
bilineare non fanno differenza, mentre l'inizializzazione di $\mathbf{A}$ pesa
molto di più {cite}`gu2022s4d`. Nel caso selettivo, in cui i parametri
dipendono dall'ingresso, la regola conta un po’ di più, ma resta una correzione
piccola: lo misura l'articolo di Mamba-3, i cui numeri sono riportati nella
{doc}`sezione sulla dualità </StateSpaceModel/dualita-e-mamba-2-3>`.

`````

## Due facce della stessa medaglia: ricorrenza e convoluzione

Supponiamo che le tre regole, cioè le matrici $\bar{\mathbf{A}}$,
$\bar{\mathbf{B}}$ e $\mathbf{C}$, restino le stesse a ogni passo; nella
teoria dei segnali un sistema di questo tipo si dice *lineare e invariante nel
tempo*, in sigla LTI. In questo caso, partendo da uno stato nullo, la stessa
uscita si può calcolare in due modi: con una forma **ricorrente**, che procede
un passo alla volta, oppure con una forma **convoluzionale**, che elabora
tutta la sequenza in una volta sola.

`````{tab} Elementare

Le due forme sono le stesse incontrate nel {doc}`capitolo sull'attenzione
lineare </AttenzioneLineare/overview>`, dove un unico calcolo si poteva leggere
in due modi, "passo dopo passo" oppure "tutto insieme".

Da un lato c'è la forma ricorrente. Parti dallo stato, aggiungi il nuovo
ingresso, ottieni il nuovo stato, leggi l'uscita e ripeti. Elabori così un
token alla volta, con una memoria che non cresce mai: è il modo adatto a
generare testo o a elaborare un flusso audio in tempo reale, ed è il modo di
lavorare di una RNN.

Dall'altro lato c'è la forma convoluzionale. Se il sistema non cambia nel
tempo, si può dimostrare che l'intera uscita è una singola convoluzione
dell'ingresso con un filtro fisso. Hai già visto il meccanismo della
convoluzione nelle {doc}`reti convoluzionali
</DeepLearning/reti-convoluzionali>`: un filtro scorre lungo il segnale, a ogni
posizione moltiplica i propri pesi per i valori che si trovano sotto di sé e
somma i prodotti. Rispetto a quelle reti
le differenze sono due. La prima è che qui il filtro è lungo quanto tutta la
sequenza, mentre là copre una piccola finestra di pochi elementi. La seconda
è che là i numeri del filtro si imparano uno per uno, mentre qui si ricavano
dalle tre regole del sistema. Per il modello questo è un vantaggio: deve
imparare le tre regole, che sono poche, e non i numeri del filtro, che sono
tanti quante le posizioni del testo.

Ciascuno di quei numeri corrisponde a una posizione, e dice quanto una parola
letta venti o mille passi fa pesa ancora sull'uscita di adesso. Nella vasca dei
due litri al minuto erano 1, 0,5, 0,25, 0,125: quanto pesa ancora un getto
entrato adesso, un minuto fa, due minuti fa, tre minuti fa.

Una convoluzione si calcola in una volta sola, in parallelo su tutta la
sequenza, ed è il tipo di calcolo adatto alle GPU durante l'addestramento.
[In pratica si addestra il modello in forma convoluzionale (veloce, parallela)
e lo si usa in inferenza in forma ricorrente (economica, una parola alla
volta)]{.pt-matita}. La funzione calcolata è la stessa, e delle due forme si
sceglie quella adatta all'occasione.

Tutto questo vale a una condizione: il filtro deve essere uno solo, lo stesso
dalla prima parola all'ultima. Se le tre regole cambiassero da una parola alla
successiva, non esisterebbe più un filtro da calcolare una volta per tutte, e
per fare il calcolo tutto insieme servirebbe un'altra strada. Mamba prenderà
quella strada, e rinuncerà al filtro unico.

`````

`````{tab} Superiore

La forma ricorrente esegue la ricorrenza discreta un passo dopo l'altro:

$$
\mathbf{h}_t = \bar{\mathbf{A}}\,\mathbf{h}_{t-1} + \bar{\mathbf{B}}\,x_t, \qquad y_t = \mathbf{C}\,\mathbf{h}_t .
$$

Ogni passo richiede $O(N^2)$ operazioni, oppure $O(N)$ se $\bar{\mathbf{A}}$ è
diagonale, e la memoria occupata è $O(N)$, costante rispetto alla lunghezza
della sequenza: è l'inferenza a costo fisso per token tipica delle RNN.

La forma convoluzionale si ottiene sostituendo ripetutamente la ricorrenza in
sé stessa, a partire da uno stato iniziale nullo:

$$
y_t = \sum_{j=0}^{t} \mathbf{C}\,\bar{\mathbf{A}}^{\,j}\,\bar{\mathbf{B}}\;x_{t-j}
    = (\mathbf{x} * \bar{\mathbf{K}})_t ,
$$

cioè una convoluzione fra l'ingresso e un kernel (in inglese *SSM convolution
kernel*)

$$
\bar{\mathbf{K}} = \big(\mathbf{C}\bar{\mathbf{B}},\; \mathbf{C}\bar{\mathbf{A}}\bar{\mathbf{B}},\; \mathbf{C}\bar{\mathbf{A}}^2\bar{\mathbf{B}},\;
\dots,\; \mathbf{C}\bar{\mathbf{A}}^{\,k}\bar{\mathbf{B}},\; \dots\big) ,
$$

dove $\bar{\mathbf{K}}$ è un filtro causale lungo quanto la sequenza. Una volta
calcolato il kernel, l'uscita $\mathbf{y} = \mathbf{x} * \bar{\mathbf{K}}$ si
ottiene per l'intera sequenza in parallelo con la trasformata di Fourier
veloce, la FFT, in tempo $O(L \log L)$, dove $L$ è la lunghezza della
sequenza. Il termine $\mathbf{C}\bar{\mathbf{A}}^{\,j}\bar{\mathbf{B}}$ misura
quanto pesa ancora sull'uscita corrente un ingresso arrivato $j$ passi prima:
è la memoria del sistema, e decade con le potenze $\bar{\mathbf{A}}^{\,j}$.

L'equivalenza $ \text{ricorrenza} \equiv \text{convoluzione} $ vale solo perché
$\bar{\mathbf{A}}, \bar{\mathbf{B}}, \mathbf{C}$ sono costanti nel tempo: [è
l'invarianza nel tempo a garantire che il kernel $\bar{\mathbf{K}}$ sia unico e
fisso]{.pt-matita}. Quando Mamba farà dipendere questi parametri
dall'ingresso, il sistema cesserà di essere LTI, il kernel di convoluzione fisso
non esisterà più e resterà soltanto lo scan ricorrente.

`````

Anche nel {doc}`capitolo sull'attenzione lineare </AttenzioneLineare/overview>`
c'era una doppia natura, con una forma parallela per addestrare e una
ricorrente per generare, ma la si otteneva con un meccanismo diverso: là un
prodotto di matrici con una maschera, qui una convoluzione con un filtro fisso.
La {doc}`sezione sulla dualità </StateSpaceModel/dualita-e-mamba-2-3>` mostrerà
in quale caso i due meccanismi coincidono. La
{numref}`fig-ssm-forma-duale` affianca le due facce.

```{figure} ../figures/ssm-forma-duale.svg
:name: fig-ssm-forma-duale
:alt: "A sinistra, sotto il titolo Forma ricorrente (inferenza, costo costante per passo), due riquadri uguali marcati SSM in fila: fra l'uno e l'altro corre la freccia dello stato h_t, dal basso entra in ciascuno il proprio ingresso x_t e verso l'alto ne esce la propria uscita y_t; una freccia tratteggiata a destra dice che la stessa cella si ripete lungo la sequenza. Sotto il disegno, le due formule della ricorrenza: h aggiornato come A-bar per h più B-bar per x, e y uguale a C per h. A destra, sotto il titolo Forma convoluzionale (addestramento, in parallelo), un unico riquadro tratteggiato lungo quanto tutta la sequenza di ingresso, il kernel K-bar, con una freccia per ogni posizione che scende sulla riga delle uscite: tutta l'uscita y in un colpo solo. Sotto, la definizione del kernel come (C B-bar, C A-bar B-bar, ...) e y uguale a x convoluto K-bar. Fra le due viste il simbolo ≡ (identicamente uguale), con sotto la scritta \"stessa funzione\" e la precisazione \"(sistema invariante, LTI)\"."
:width: 85%

Le due facce dello stesso modello, quando le sue regole non cambiano da un
passo all'altro. A sinistra si procede **passo dopo passo**: lo stato si
aggiorna una parola alla volta, ed è il modo economico per generare. A destra si
calcola **tutto insieme**: un unico filtro, lungo quanto la sequenza, produce
tutte le uscite in una volta sola, ed è il modo veloce per addestrare. Il
simbolo al centro indica che il calcolo è lo stesso, scritto in due modi. Nelle
formule $\mathbf{h}$ è lo stato, $x$ l'ingresso e $y$ l'uscita;
$\bar{\mathbf{A}}$, $\bar{\mathbf{B}}$ e $\mathbf{C}$ sono le tre regole
(quanto lo stato cala da solo, come l'ingresso vi entra, come se ne legge
l'uscita), e $\bar{\mathbf{K}}$ è il filtro.
```

## HiPPO e S4: ricordare a lungo

Nei modelli reali lo stato è un vettore $\mathbf{h} \in \mathbb{R}^N$ di pochi
numeri: in S4, $N = 64$ per canale. Resta da capire come uno stato così
piccolo possa ricordare qualcosa accaduto migliaia di passi prima.

Consideriamo una transizione scalare $\bar{a} \in (0,1)$. Il contributo di un
ingresso arrivato $k$ passi prima pesa $\bar{a}^{\,k}$. Ad esempio, con
$\bar{a} = 0{,}9$, che come decadimento è già lento, dopo cinquanta passi del
contributo resta $0{,}9^{50} \approx 0{,}005$, cioè mezzo per cento. Dopo cento
passi ne resta $0{,}9^{100} \approx 2{,}7 \cdot 10^{-5}$, cioè mezzo per cento
di mezzo per cento.

È lo stesso decadimento esponenziale che mette in difficoltà le RNN classiche,
sia in avanti, dove cancella il ricordo, sia all'indietro, dove produce il
problema del gradiente che svanisce. Questa è una delle ragioni
per cui sono nate le LSTM e le GRU, con i loro cancelli (*gate*) che decidono a
ogni passo quanto lasciar passare e quanto trattenere
{cite}`hochreiter1997long`. Negli SSM la soluzione sta invece nella scelta di
$\mathbf{A}$, la regola con cui lo stato decade: presa a caso, dà una memoria
corta; costruita con criterio, può darne una lunghissima.

`````{tab} Elementare

Stai leggendo un romanzo lunghissimo, e mentre leggi tieni aggiornata una sola
pagina di appunti. La pagina non si allunga mai: per far entrare una riga
nuova, una riga vecchia deve stringersi. Se ogni frase nuova cancellasse la
precedente, alla fine sulla pagina resterebbe soltanto l'ultimo capitolo.

Esiste un modo migliore di riempire la pagina, e nasce da una domanda precisa:
fra tutte le pagine di appunti che stanno in quello spazio, quale permetterebbe
di riscrivere il romanzo intero commettendo meno errori? La risposta si chiama
**HiPPO**. Con HiPPO la pagina si costruisce a strati: prima l'idea generale,
poi gli snodi principali, poi i dettagli più fini, distribuiti su tutto il
romanzo e non soltanto sull'ultimo capitolo. Il passato lontano viene
riassunto in modo sempre più sommario, ma non scompare del tutto.

La pagina arriva già impostata prima che la lettura cominci, con lo spazio
ripartito fra gli strati. Chi parte da questa pagina impostata ha una memoria
lunga senza dover fare altro. Chi parte da una pagina bianca qualunque
ricorda soltanto le ultime frasi, e continuare a leggere non gli allunga la
memoria.

S4 parte da quella pagina impostata e ci aggiunge la velocità. Per addestrarsi
in fretta, S4 ha bisogno di sapere in anticipo quanto ogni frase già letta pesa
sull'appunto di adesso. Si tratta di un elenco lungo quanto il romanzo, e
calcolarlo voce per voce vorrebbe dire ripercorrere la storia da capo ogni
volta. Ridisegnare la pagina per renderla facile da calcolare non era una
soluzione, perché chi modifica quel disegno perde, insieme al disegno, anche
la memoria lunga.

Il disegno di HiPPO, però, si può scomporre in due parti. Nella prima ogni riga
della pagina si aggiorna per conto suo, senza guardare le altre, e per righe di
questo tipo l'elenco dei pesi si scrive con una formula, tutto in una volta. La
seconda parte è un piccolo ritocco, composto di pochi elementi, che lega le
righe fra loro; un ritocco di questo tipo si sistema alla fine con un solo
calcolo in più. In questo modo l'intero elenco si ottiene in blocco.

In sintesi, [la pagina di partenza dà a S4 la memoria, e la scomposizione gli
dà la velocità]{.pt-matita}.

Con tutte e due, S4 è il primo modello che risolve **Path-X**, la prova più
difficile del *Long Range Arena*, l'insieme di compiti sulle dipendenze a
lunghissimo raggio. In Path-X il modello osserva un'immagine di 128 pixel per
128, letta un pixel alla volta come se fosse un testo: 128 per 128 fanno
$16\,384$ passi. Alla fine deve dire se due puntini sono collegati da un tratto
oppure no, e per rispondere deve mettere in relazione parti dell'immagine che
nella fila dei pixel sono lontanissime. Su questa prova i Transformer
restavano al livello di chi tira a indovinare. Fuori dal Long Range Arena,
sulle immagini e sul linguaggio, S4 riduce lo svantaggio rispetto ai
Transformer, senza però annullarlo.

Nel passaggio da HiPPO a S4, d'altra parte, si perde una qualità. Il modo di
prendere appunti di HiPPO non dipende dalla lunghezza del romanzo: che il
romanzo abbia cento pagine o mille, la pagina di appunti resta una sola e si
riadatta man mano che la storia si allunga. S4 fissa questo procedimento in un
modello che avanza a passi tutti uguali, e da quel momento la distanza su cui
ricordare va decisa prima di cominciare a leggere.

Il rimedio consiste nel non deciderla una volta sola. Un modello reale tiene
molte pagine di appunti insieme, e ogni pagina ha un suo intervallo, quello che
stabilisce quanta parte della storia entra in un passo. Questi intervalli
vengono distribuiti su una gamma ampia di valori, dai brevissimi ai
lunghissimi, e in questo modo le pagine si dividono il lavoro: una segue
l'ultima riga, un'altra il capitolo intero.

`````

`````{tab} Superiore

HiPPO (*High-order Polynomial Projection Operators*, Gu et al., 2020,
{cite}`gu2020hippo`) formalizza la compressione online di un segnale come la
sua {doc}`proiezione ottima </Matematica/ortogonalita-proiezioni>` su una base
di polinomi ortogonali, ad esempio i polinomi di Legendre, rispetto a una
misura definita sul passato. Lo stato $\mathbf{h}(t)$ è il vettore dei
coefficienti di questa proiezione, e ricostruisce con l'errore minimo tutto il
segnale osservato fino a quell'istante. La variante **HiPPO-LegS** (*scaled
Legendre*) usa una misura che copre uniformemente tutta la storia, ed è per
costruzione robusta alla scala temporale. L'operatore originale, infatti, è
variabile nel tempo (il suo passo è $1/t$, non $\Delta$) e non ha alcun
iperparametro di scala, tanto che dilatare l'ingresso dilata semplicemente
l'uscita.

Si noti che cosa S4 eredita e che cosa no: prende la *matrice* LegS ma non
quella robustezza, perché congela la matrice dentro un sistema LTI con passo
$\Delta$ costante. In un sistema di questo tipo la scala temporale torna a
essere fissata da $\Delta$, che per questo non si sceglie a caso: lo si
inizializza su una gamma ampia di ordini di grandezza, tipicamente con una
distribuzione log-uniforme fra $10^{-3}$ e $10^{-1}$, per coprire orizzonti di
memoria diversi. Il risultato pratico di HiPPO è una matrice $\mathbf{A}$
specifica, la
*matrice HiPPO*, con cui si inizializza l'SSM per dotarlo di una memoria a
lungo raggio. Per LegS, con indici $n, k = 0, \dots, N-1$,

$$
A_{nk} = -\begin{cases} \sqrt{2n+1}\,\sqrt{2k+1} & n > k \\ n+1 & n = k \\ 0 & n < k \end{cases}
\qquad
B_n = \sqrt{2n+1},
$$

che è triangolare inferiore: il coefficiente di grado $n$ riceve contributi
soltanto da sé stesso e dai coefficienti di grado più basso, e gli autovalori
sono gli elementi della diagonale.

S4 (*Structured State Space Sequence model*, Gu, Goel e Ré, ICLR 2022,
{cite}`gu2022s4`) parte da qui, ma non è il primo strato a farlo. Il *Linear
State-Space Layer* (LSSL) {cite}`gu2021combining`, dello stesso gruppo e
comparso su arXiv cinque giorni prima, inizializzava già $\mathbf{A}$ con
HiPPO-LegS e simulava il sistema lineare come strato di una rete. Sul MNIST a
pixel permutati (pMNIST), con una $\mathbf{A}$ casuale ci si ferma intorno al
62 per cento, mentre partendo dalla matrice HiPPO si arriva al 98,8
{cite}`gu2021combining`.

Il limite dell'LSSL era computazionale. Per costruire il kernel
$\bar{\mathbf{K}}$ servono le potenze $\bar{\mathbf{A}}^{\,j}$ fino a
$j = L-1$, e calcolarle direttamente richiede $O(N^2 L)$ operazioni, un costo
proibitivo per stati e sequenze grandi. S4 non impone una struttura ad
$\mathbf{A}$, perché così perderebbe la matrice che dà la memoria lunga.
[Dimostra invece (Teorema 1 dell'articolo) che le
matrici HiPPO possiedono già una struttura sfruttabile]{.pt-matita}, la
struttura **normale più basso rango** (*normal plus low-rank*, NPLR):

$$
\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda} \mathbf{V}^{*} - \mathbf{P} \mathbf{Q}^{\top},
$$

con $\mathbf{V}$ unitaria, $\boldsymbol{\Lambda}$ diagonale e
$\mathbf{P}\mathbf{Q}^{\top}$ una correzione di rango basso ($\mathbf{P}$ e
$\mathbf{Q}$ sono matrici «alte e strette»). Coniugando con $\mathbf{V}$ si
passa alla forma *diagonale più basso rango* (DPLR),
$\boldsymbol{\Lambda} - \tilde{\mathbf{P}}\tilde{\mathbf{Q}}^{*}$, che è quella
su cui l'algoritmo lavora.

Si noti quali autovalori sono in gioco. La matrice $\boldsymbol{\Lambda}$
raccoglie gli autovalori della parte normale, non quelli di $\mathbf{A}$, e per
la HiPPO-LegS i due insiemi sono molto diversi: gli autovalori di $\mathbf{A}$
sono reali, $-1, \dots, -N$, mentre quelli di $\boldsymbol{\Lambda}$ hanno
tutti parte reale $-1/2$ e parti immaginarie crescenti. La coniugazione non
cambia gli autovalori di $\mathbf{A}$, perché è una similitudine; la retta
verticale su cui stanno gli altri appartiene alla parte normale, quella che
resta dopo aver scorporato la correzione di rango basso. Il vantaggio sta qui:
una matrice normale ha una base ortonormale di autovettori, mentre la base di
autovettori di $\mathbf{A}$ diventa rapidamente mal condizionata al
crescere di $N$, al punto da rendere impraticabile la diagonalizzazione
diretta. Per questo l'algoritmo lavora sulla forma DPLR.

Con questa struttura il kernel non si calcola più elevando a potenza una
matrice piena. Lo si ottiene passando alla sua *funzione generatrice*,
valutata sulle radici dell'unità. Il calcolo sfrutta l'identità di Woodbury,
che dà l'inversa di una matrice «diagonale + basso rango», e un kernel di
Cauchy. Il costo diventa quasi-lineare in $N + L$. S4, dunque, conserva la
matrice dell'LSSL e ne cambia l'algoritmo: a dimensione 512 il suo strato è
circa trenta volte più veloce di quello dell'LSSL e occupa circa quattrocento
volte meno memoria {cite}`gu2022s4`.

Uno strato S4 contiene molti SSM a ingresso scalare. Dato un ingresso a $H$
canali, lo strato applica $H$ copie indipendenti dell'SSM, una per canale,
ciascuna con il proprio passo $\Delta$ e con i suoi $5N$ parametri
addestrabili ($\boldsymbol{\Lambda}$, $\mathbf{P}$, $\mathbf{Q}$,
$\mathbf{B}$, $\mathbf{C}$). Poi combina i canali con una proiezione lineare
applicata posizione per posizione e con una non linearità. I parametri per
strato sono $O(H^2) + O(HN)$, e un passo della ricorrenza richiede $O(N)$
operazioni per canale {cite}`gu2022s4`.

Il guadagno non è soltanto teorico. Quando genera un token alla volta, S4 non
ha una cache che cresce e produce ogni uscita a costo costante, mentre un
Transformer deve rileggere tutto il contesto. Sul Long Range Arena, il banco
di prova delle dipendenze a lunghissimo raggio, S4 è inoltre il primo modello
a risolvere Path-X, il compito su sequenze da $16\,384$ elementi su cui i
Transformer restavano al livello del caso. Su immagini e linguaggio, secondo
l'articolo, S4 riduce nettamente il divario di qualità con i Transformer, ma non
lo annulla.

`````

## Tappe verso il linguaggio

S4 mostrò che uno stato piccolo, se ben costruito, gestisce le sequenze lunghe
meglio dell'attenzione. Sul linguaggio, però, restava leggermente indietro: su
WikiText-103 raggiungeva una perplessità di 20,95, contro i 20,51 del
Transformer di cui aveva sostituito l'attenzione {cite}`gu2022s4`. Mamba sarà
il primo modello senza attenzione a eguagliare in perplessità una
configurazione di Transformer molto curata, la Transformer++
{cite}`gu2023mamba`. Fra i due si collocano alcuni lavori del 2022 e del 2023,
ciascuno dedicato a una parte del problema.

`````{tab} Elementare

Fra questi lavori ne consideriamo tre. **S5** (2023) semplifica il modello di
S4 e, soprattutto, mostra che la forma «passo dopo passo» non è necessariamente
lenta. A prima vista dovrebbe esserlo, perché ogni passo ha bisogno del
risultato del precedente. Due passi consecutivi, però, si possono fondere in un
passo solo, che fa il lavoro di tutti e due; e poiché le fusioni di coppie
diverse non dipendono l'una dall'altra, si possono eseguire tutte nello stesso
momento. Un turno di fusioni dimezza i passi rimasti, il turno successivo li
dimezza ancora, e dopo pochi turni si arriva in fondo alla sequenza. Il calcolo
per esteso si vedrà con Mamba, che eredita lo stesso procedimento.

**H3** (2023) affronta invece la memoria «a richiamo», la capacità di
ritrovare più avanti un'informazione già letta ("chi era il soggetto di quella
frase?"). I modelli di questa famiglia trattavano ogni parola con la stessa
regola, e per questo faticavano a farlo. H3 attenua la difficoltà accoppiando
due memorie
con un cancello che regola quanto passa dall'una all'altra: in questo modo il
modello riesce a trattenere un'informazione finché gli serve. Il modo in cui H3
assembla questi elementi diventerà il blocco di Mamba.

**Hyena** (2023), infine, segue la strada più diretta. Se l'elemento decisivo è
un filtro lungo che scorre su tutta la frase (come i filtri delle reti
convoluzionali, ma lungo quanto l'intero testo), conviene imparare direttamente
il filtro, senza passare dal sistema dinamico. Hyena adotta però un
accorgimento: non impara i numeri del filtro uno per uno, perché sarebbero un
elenco lungo quanto il testo, e affida il disegno del filtro a una piccola
rete. Così le cose da imparare restano poche, come nei modelli precedenti;
cambia soltanto chi disegna il filtro. Il modello che ne esce funziona quasi
come l'attenzione, con un costo molto minore. Hyena, più che una tappa, è una
strada parallela: Mamba abbandonerà il filtro lungo, e Hyena resterà il
concorrente con cui confrontarsi.

`````

`````{tab} Superiore

Il primo passo, che Mamba darà per scontato, consiste nell'eliminare da S4 la
correzione di rango basso. DSS {cite}`gupta2022dss` e poi S4D {cite}`gu2022s4d`
mostrano che con $\mathbf{A}$ soltanto diagonale la qualità resta vicina a
quella di S4, purché l'inizializzazione sia scelta con cura. Funzionano bene,
in particolare, la parte normale di LegS (S4D-LegS) e la più semplice
$a_n = -\tfrac12 + i\pi n$ (S4D-Lin). Gli autovalori di S4D-LegS hanno parte
reale $-\tfrac12$ e parti immaginarie che vanno come l'inverso dell'indice,
secondo una congettura dell'articolo verificata numericamente; la formula chiusa
che ne discende è S4D-Inv. S4D-Lin prende le frequenze di Fourier di
un'altra matrice HiPPO, la FouT.

Conservare gli autovalori di LegS, invece, non basta. L'inizializzazione reale
$a_n = -(n+1)$ (S4D-Real) ha gli stessi autovalori di LegS, eppure nelle
ablazioni di S4D perde circa cinque punti e mezzo su sCIFAR e dieci su Speech
Commands rispetto a S4D-Inv, e quasi sei e dieci e mezzo rispetto a S4D-Lin.
Con una matrice diagonale il kernel diventa una somma di $N$ esponenziali,
$\bar K_j = \sum_n C_n\, e^{j\Delta a_n}\, \bar b_n$, che si calcola con una
matrice di Vandermonde, senza Cauchy né Woodbury.

La $\mathbf{A}$ diagonale e reale di Mamba è l'inizializzazione di S4D-Real.
Mamba la sceglie per una ragione che il caso LTI non mette in luce: con l'SSM
selettivo e sul linguaggio, nelle ablazioni del suo articolo S4D-Real supera
S4D-Lin (perplessità 8,71 contro 9,16). I numeri complessi servono invece per
i segnali continui, tanto che l'audio è l'unico esperimento di Mamba che li
usa {cite}`gu2023mamba`.

S5 (Smith, Warrington e Linderman, ICLR 2023, {cite}`smith2023s5`) semplifica
S4 su due fronti. In primo luogo usa un unico SSM **MIMO** (a più ingressi e
più uscite) con matrice $\mathbf{A}$ diagonale, invece di tanti SSM scalari
indipendenti. In secondo luogo, e questo conta di più per il seguito,
abbandona la convoluzione calcolata con la FFT e ottiene la ricorrenza con un
**parallel scan**: un algoritmo che, sfruttando l'associatività della
ricorrenza lineare, la esegue in parallelo in un tempo logaritmico nella
lunghezza. È il collegamento diretto con lo scan che sarà il cuore di Mamba: la
forma ricorrente smette di essere quella "lenta" e diventa anch'essa
parallelizzabile.

H3 (*Hungry Hungry Hippos*, Fu, Dao et al., ICLR 2023, {cite}`fu2023h3`)
affronta il punto debole degli SSM sul linguaggio, il **recall associativo**,
cioè la capacità di ritrovare a distanza un'informazione già vista ("chi era il
soggetto di quella frase?"). Un SSM LTI puro fatica a copiare e a confrontare
token, operazioni che l'attenzione esegue con naturalezza. H3 impila due SSM,
uno a spostamento (*shift*) e uno diagonale, intervallati da un **gating
moltiplicativo**: un prodotto elemento per elemento fra due rami, che permette
al modello di confrontare token vicini e di "trattenere" un valore finché
serve. Con l'aggiunta di pochissimi strati di attenzione, gli ibridi basati su
H3 arrivano a dimensioni fino a 2,7 miliardi di parametri e sono competitivi
con i Transformer.

Hyena (Poli, Massaroli et al., ICML 2023, {cite}`poli2023hyena`) porta il
ragionamento alla sua conclusione: se l'elemento utile è una convoluzione
lunga, la si può apprendere direttamente. Il modello impila **convoluzioni
lunghe implicite** (filtri lunghi quanto la sequenza, ma parametrizzati da una
piccola rete invece che memorizzati numero per numero), alternate a un gating
controllato dai dati. Non è un SSM in senso stretto, ma condivide con gli SSM
il meccanismo di fondo: entrambi calcolano l'uscita come una
convoluzione lunga, ed entrambi richiedono un tempo $O(L \log L)$ con la FFT.
Hyena mostra che si può avvicinare la qualità dell'attenzione senza usare
l'attenzione, con le sole convoluzioni; nell'articolo di Mamba compare come
termine di confronto, non come componente {cite}`gu2023mamba`.

`````

Restava però un limite comune a tutti questi modelli. Il nucleo che accumula il
passato (la ricorrenza di S4 e di S5, la convoluzione lunga di Hyena) è LTI:
aggiorna lo stato con la stessa regola per ogni token, senza poter *scegliere*
che cosa ricordare in base al contenuto. In altri termini, [una parola
importante e una virgola aggiornano lo stato con la stessa regola
fissa]{.pt-matita}. I cancelli di H3 e di Hyena dipendono dai dati, ma
agiscono posizione per posizione e non lungo la sequenza, e per questo non
decidono che cosa entra nello stato e che cosa ne esce. Superare questo
vincolo (rendere il nucleo variabile nel tempo, capace di selezionare) è il
passo che porta a {doc}`Mamba </StateSpaceModel/mamba>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un SSM nasce da un sistema che evolve nel tempo, come la vasca con il
  rubinetto aperto e lo scarico socchiuso. Il livello dell'acqua è lo stato,
  una fotografia compatta del passato che basta a prevedere il futuro. Il
  sistema ha tre regole: come lo stato si muove in assenza di ingresso (la
  vasca cala, altri sistemi ondeggiano o crescono), come l'ingresso lo fa
  salire e come si legge l'uscita. Gli SSM sono l'altra strada, complementare
  all'attenzione lineare, verso un modello che gestisce i testi lunghi senza
  che il costo cresca a dismisura.
- Per applicarlo a una sequenza (parole, campioni audio) bisogna misurare a
  intervalli regolari e ricostruire che cosa accade *tra* un campione e il
  successivo. Le regole per farlo sono più d'una e non vanno confuse. Quelle di
  S4 e di Mamba tengono tutte e due fermo l'ingresso per l'intero tratto; S4
  stima con un trapezio quanto lo stato cala nel frattempo, mentre Mamba lo
  calcola esattamente (è lo *zero-order hold*, la tenuta di ordine zero). Per
  calcolare quanta parte di ciò che entra rimane nella memoria, però, Mamba si
  accontenta dell'approssimazione più semplice, quella a rettangoli: è la parte
  che il modello più recente della famiglia, Mamba-3, calcolerà con i trapezi.
- Finché le regole non cambiano da un passo all'altro, lo stesso calcolo si
  può fare in due modi: passo dopo passo, un token alla volta e con una memoria
  che non cresce mai, che è il modo economico per generare; oppure tutto
  insieme, con un unico filtro lungo che scorre sulla sequenza, che è il modo
  parallelo, adatto ad addestrare il modello sulle GPU. Il modello si addestra
  nel secondo modo e si usa nel primo: è la stessa doppia natura vista con
  l'attenzione lineare.
- L'equivalenza vale solo finché quelle regole restano fisse. Mamba le farà
  dipendere da ciò che legge, e a quel punto il filtro unico non esisterà più:
  resterà la ricorrenza, e per eseguirla in parallelo servirà un'altra strada,
  lo scan.
- HiPPO (Gu et al., 2020) è un metodo pensato apposta per riassumere una storia
  lunghissima in pochi numeri, come appunti a più livelli su un romanzo:
  stabilisce da quali numeri partire perché uno stato piccolo abbia una memoria
  lunga. S4 (2022) parte da lì e rende veloce il calcolo del filtro, sfruttando
  il fatto che quei numeri si scompongono in una parte semplice e in un piccolo
  ritocco. S4 è anche il primo modello a risolvere Path-X (sequenze da
  $16\,384$ elementi), la prova più difficile del Long Range Arena, l'insieme di
  compiti sulle dipendenze a lunghissimo raggio.
- Fra le tappe verso il linguaggio, S5 e H3 preparano Mamba. S5 mostra che
  anche il calcolo passo dopo passo si può svolgere quasi tutto in parallelo;
  H3 usa due memorie e un cancello che regola quanto passa dall'una all'altra,
  per ritrovare a distanza un'informazione già letta. Hyena, che impara
  direttamente il filtro lungo, è la strada che Mamba non prende.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un SSM nasce da un sistema dinamico continuo
  $\mathbf{h}'(t)=\mathbf{A}\,\mathbf{h}(t)+\mathbf{B}\,u(t)$,
  $y(t)=\mathbf{C}\,\mathbf{h}(t)$, in cui lo stato $\mathbf{h}$ è una
  statistica sufficiente del passato, $\mathbf{A}$ è la dinamica interna,
  $\mathbf{B}$ la matrice d'ingresso e $\mathbf{C}$ la matrice d'uscita. È
  l'altra strada verso un costo lineare nella lunghezza della sequenza,
  complementare all'attenzione lineare.
- Per applicarlo a sequenze discrete servono un passo $\Delta$ e una regola di
  discretizzazione, che ricostruisce che cosa accade *tra* un campione e il
  successivo. Le regole sono più d'una e non vanno confuse. S4 usa la
  trasformazione bilineare (il trapezio sulla dinamica dello stato, con
  l'ingresso tenuto fermo); Mamba usa lo *zero-order hold* (ZOH: l'ingresso
  resta fermo per tutto l'intervallo), da cui ottiene la transizione
  $\bar{\mathbf{A}}=\exp(\Delta \mathbf{A})$. Per il termine d'ingresso, però,
  l'implementazione di Mamba adotta l'approssimazione a rettangoli,
  $\bar{\mathbf{B}}=\Delta \mathbf{B}$ (il metodo di Eulero, cioè lo ZOH
  troncato al prim'ordine): è la parte che Mamba-3 calcolerà con i trapezi.
- Se il sistema discretizzato è invariante nel tempo (LTI), la stessa funzione
  ha due forme equivalenti: quella ricorrente,
  $\mathbf{h}_t=\bar{\mathbf{A}}\mathbf{h}_{t-1}+\bar{\mathbf{B}}x_t$, con
  un'inferenza il cui costo per passo non dipende dalla lunghezza, e quella
  convoluzionale, $\mathbf{y}=\mathbf{x}*\bar{\mathbf{K}}$, che permette
  l'addestramento parallelo. Si addestra in forma convoluzionale e si esegue
  l'inferenza in forma ricorrente: è la stessa doppia natura vista con
  l'attenzione lineare.
- Questa equivalenza vale solo se
  $\bar{\mathbf{A}},\bar{\mathbf{B}}, \mathbf{C}$ sono costanti. Mamba la
  romperà rendendo questi parametri dipendenti dall'ingresso, e a quel punto
  resterà soltanto lo scan.
- HiPPO (Gu et al., 2020) sceglie $\mathbf{A}$ proiettando la storia su
  polinomi ortogonali, e questa scelta dà a uno stato piccolo una memoria a
  lungo raggio. L'LSSL aveva già usato quella matrice in uno strato, a un costo
  di $O(N^2L)$. S4 (2022) *dimostra* che le matrici HiPPO sono già normali più
  basso rango e, coniugando, le riduce alla forma diagonale + basso rango, con
  cui il kernel si calcola in tempo quasi-lineare in $N+L$. S4 è il primo
  modello a risolvere Path-X (sequenze da $16\,384$ elementi) sul Long Range
  Arena.
- Le tappe verso il linguaggio sono DSS e S4D (la sola diagonale; da S4D-Real
  viene la $\mathbf{A}$ reale di Mamba), S5 (SSM MIMO + parallel scan) e H3
  (due SSM + gating per il recall associativo, e il blocco che Mamba
  riprende). Hyena (convoluzioni lunghe implicite) è una strada parallela. Il
  nucleo di tutti questi modelli resta LTI.
```

`````
