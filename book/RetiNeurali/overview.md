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
alle parti che lo compongono. Prima, però, va chiarito quanto un neurone
artificiale somigli davvero a un neurone del cervello.

## Un'ispirazione, non una copia

Un neurone biologico riceve i segnali attraverso le sue diramazioni d'ingresso,
i **dendriti**, e li somma nel corpo cellulare. Se il totale supera una soglia,
il neurone emette un impulso. L'impulso percorre l’**assone**, cioè il
prolungamento d'uscita, fino alle **sinapsi**, i punti di contatto con gli
altri neuroni. A questa descrizione si ispira il neurone artificiale, che è un
modello molto semplificato e non una copia: un neurone reale è una cellula
viva, governata da una chimica che non riproduciamo. [Il neurone artificiale ne
prende in prestito una sola idea]{.pt-matita} (*sommare tanti segnali e
decidere*) e la trasforma in aritmetica.

`````{tab} Elementare

La giuria di un festival deve decidere quali film ammettere in concorso, e per
ogni film risponde "sì" oppure "no". I giurati sono tre: un loro sì vale uno,
un loro no vale zero. I voti, però, non contano tutti allo stesso modo: il
presidente moltiplica ciascuno per un numero che dice quanto si fida di quel
giurato, e che si chiama **peso**.

L'esperta ha peso $4$, il giurato distratto in fondo alla sala ha peso $1$. Il
terzo ha un peso negativo, $-2$: di solito gli piacciono i film che poi il
pubblico boccia, e per questo il suo sì è un motivo per dire no.

Anche il presidente ha una propria inclinazione, verso il sì o verso il no, già
prima di ascoltare la giuria. È un altro numero, che si aggiunge al totale e si
chiama **bias**: il nostro presidente è severo, e il suo vale $-1$.

Consideriamo un film che ha il sì dell'esperta e del giurato distratto, ma non
quello del terzo. Il totale è $4+1-1=4$. Per essere ammessi bisogna arrivare a
una soglia, che qui è $3$, quindi il verdetto è "sì". Se anche il terzo giurato
vota sì, il totale scende a $4+1-2-1=2$, e il verdetto diventa "no". Un neurone
artificiale fa lo stesso con i numeri che riceve in ingresso: li moltiplica per
i pesi, li somma, aggiunge il bias e decide.

Un verdetto di questo tipo non distingue il film ammesso di stretta misura da
quello ammesso con largo margine. Anche per questo le reti di oggi preferiscono
un'uscita graduata: il presidente dichiara di quanto il totale supera la
soglia, e dichiara zero se non la supera. Per il primo film dichiara $4-3=1$,
per il secondo zero. (Zero vale anche per un totale di $3$ esatto: il film è
ammesso, ma senza margine.) Questo numero può poi fare da voto in una seconda
giuria, ad esempio quella dei premi, che saprà così con quanto margine il film
è stato ammesso.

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
delle volte, la ReLU $\max(0,z)$ o una sua variante (la sigmoide si indica con
$\sigma$). Il nucleo del calcolo, $\mathbf{w}^\top\mathbf{x}$, è il prodotto
scalare della {doc}`sezione di algebra lineare </Matematica/algebra-lineare>`.

`````

## 1943–1958: il neurone formale e il percettrone

La storia comincia in piena Seconda guerra mondiale. Nel 1943 il neurofisiologo
Warren McCulloch e il logico Walter Pitts pubblicano *A Logical Calculus of the
Ideas Immanent in Nervous Activity*. Vi dimostrano che una rete di neuroni
"tutto-o-niente" (soltanto accesi o spenti) può calcolare qualunque **funzione
logica**, cioè qualunque regola che riceve in ingresso dei sì e dei no e
risponde sì oppure no. La loro rete, però, era soltanto un modello teorico e
non imparava: i pesi doveva stabilirli a mano chi la progettava.

Esempi di funzioni logiche sono l’*e* (**AND**), che risponde sì solo se tutti
gli ingressi sono sì, l’*o* (**OR**), che risponde sì se almeno un ingresso è
sì ({numref}`fig-and-or`), il *non* (**NOT**), che rovescia l'unico ingresso
che riceve, e tutte le regole che si ottengono combinandoli.

```{figure} ../figures/funzioni-logiche-and-or.svg
:name: fig-and-or
:alt: "Due fogli a quadretti, uno per l'AND e uno per l'OR, con i quattro casi agli angoli di un quadrato. Nell'AND il solo sì è (1,1), nell'OR sono sì tutti i casi tranne (0,0). In entrambi i fogli una retta separa i sì dai no."
:width: 100%

Le funzioni AND e OR su un foglio a quadretti. Con $1$ per il sì e $0$ per il
no, ogni caso è un punto: il primo ingresso si legge in orizzontale, il secondo
in verticale. I punti pieni sono i casi in cui la risposta è sì. In entrambi i
fogli basta una retta per separare i sì dai no.
```

Il salto di qualità arriva nel 1958, quando Frank Rosenblatt presenta il
**percettrone**, un neurone che, oltre a decidere, *impara*: corregge i propri
pesi in base agli errori che commette. Il *New York Times* riferisce che la
Marina vi vede una macchina che un giorno parlerà e avrà coscienza di sé.

`````{tab} Elementare

Il percettrone impara come un allievo seguito da un maestro severo. Mettiamolo
al posto del presidente della giuria, senza dirgli quanto fidarsi di ciascun
giurato: deve scoprirlo da solo. Il maestro gli ripropone più volte gli stessi
film, già usciti, di cui sa se sono piaciuti al pubblico. Di ogni film
l'allievo riceve i voti dei giurati, uno per ogni sì e zero per ogni no, e
risponde a una domanda: è piaciuto, sì oppure no? Il maestro gli dice soltanto
se ha sbagliato.

L'allievo corregge i pesi solo quando sbaglia: se la risposta è giusta li
lascia come sono, perché per quel film hanno funzionato. Se doveva dire sì e ha
detto no, il totale era troppo basso: alza allora i pesi dei giurati che
avevano votato sì, e alza anche il bias. Davanti allo stesso film il totale
sarà più alto di prima, e raggiungerà la soglia o almeno le si avvicinerà. Se
invece doveva dire no e ha detto sì, il totale era troppo alto, e l'allievo
abbassa gli stessi numeri.

Di quanto li sposta? Prima di cominciare si stabilisce un passo di correzione,
ad esempio $0{,}5$, che a ogni errore si moltiplica per il voto del giurato.
Chi ha detto sì vale uno, e il suo peso si sposta di $0{,}5\cdot1=0{,}5$. Chi
ha detto no vale zero, e il suo peso resta dov'era. Il bias si sposta sempre di
un passo intero.

Quando può smettere? Supponiamo che al pubblico siano piaciuti i film a cui
l'esperta ha detto sì, qualunque cosa abbiano votato gli altri due. Dei pesi
giusti allora esistono: basta che conti soltanto il voto dell'esperta.
L'allievo non lo sa, ma una correzione dopo l'altra arriva a pesi che
funzionano, questi o altri. A quel punto fa un giro intero di film senza
sbagliare: non ha più niente da correggere, e può smettere. In generale, [se
per i film del maestro dei pesi giusti esistono, l'allievo ne trova di sicuro,
dopo un numero finito di correzioni]{.pt-matita}.

A volte, però, non esistono. Prendiamo due soli giurati, e un pubblico a cui
sono piaciuti i film sui quali i due erano in disaccordo (è lo XOR, che
incontreremo fra poco). Se entrambi hanno detto no, il totale deve restare
sotto la soglia; se ha detto sì uno solo, chiunque sia, deve raggiungerla. Il
sì di ciascuno deve quindi alzare il totale, ma allora due sì insieme lo alzano
ancora di più, e l'allievo risponde sì anche al film piaciuto a entrambi, che
il pubblico ha bocciato. Se abbassa i pesi fino a escluderlo, sbaglia almeno
uno degli altri. Un errore resta sempre, e l'allievo si corregge all'infinito.

Dall'esterno i due casi si somigliano: finché l'allievo ogni tanto sbaglia, non
si capisce se è a un passo dalla soluzione o se non ci arriverà mai.

`````

`````{tab} Superiore

Il percettrone produce una decisione binaria

$$
\hat{y} = g(\mathbf{w}^\top \mathbf{x} + b),
$$

dove $g$ è la funzione a gradino ($g(z)=1$ se $z\ge 0$, $0$ altrimenti). I
parametri si aggiornano con la **regola di apprendimento del percettrone**, che
si applica a ogni esempio $(\mathbf{x}, y)$ classificato male, ripassando più
volte tutti gli esempi:

$$
\mathbf{w} \leftarrow \mathbf{w} + \eta\,(y - \hat{y})\,\mathbf{x},
\qquad
b \leftarrow b + \eta\,(y - \hat{y}),
$$

dove $y\in\{0,1\}$ è l'etichetta corretta, $\hat{y}$ è la predizione ed
$\eta>0$ è il learning rate. Se la predizione è giusta, $y - \hat{y}$ vale zero
e i parametri non cambiano. Per questa regola vale il **teorema di
convergenza**: [se i dati sono linearmente separabili, la regola trova in un
numero finito di passi un iperpiano che li separa]{.pt-matita}. Il teorema non
compare nell'articolo del 1958, che presenta il modello: Rosenblatt lo dimostra
in *Principles of Neurodynamics* del 1962 {cite}`rosenblatt1962principles`, e
la forma breve che si cita oggi si deve a Novikoff
{cite}`novikoff1962convergence`.

Se invece i dati non sono separabili, qualunque iperpiano classifica male
almeno un esempio: a ogni passata c'è quindi una nuova correzione, e la regola
non si ferma mai.

`````

## L'inverno: lo scandalo dello XOR (1969)

Nel 1969 Marvin Minsky e Seymour Papert pubblicano *Perceptrons*
{cite}`minsky1969perceptrons`, un libro di matematica rigorosa, passato alla
storia per un risultato che si dimostra in poche righe.

Il risultato riguarda i limiti del neurone singolo. Con due ingressi ogni caso
è un punto su un foglio, come nella {numref}`fig-and-or`, e [un neurone solo,
quando deve dividere i casi in due gruppi, sa tracciare una linea retta e
nient'altro]{.pt-matita}. Separa quindi soltanto i casi che una retta può
dividere, e che per questo si dicono linearmente separabili. Per l'AND e per
l'OR la retta esiste; per altre regole altrettanto semplici no. L'esempio che
tutti ricordano è lo **XOR**, l’«o esclusivo», che risponde sì quando i due
ingressi sono diversi e no quando sono uguali ({numref}`fig-xor-quadretti`).
Nel 1969 questo limite era già noto.

```{figure} ../figures/xor-foglio-a-quadretti.svg
:name: fig-xor-quadretti
:alt: "Due fogli a quadretti con i quattro casi dello XOR: i sì sono (0,1) e (1,0), i no (0,0) e (1,1), in angoli opposti di un quadrato. In ogni foglio una retta prova a separarli, e un caso resta dalla parte sbagliata: (1,1) nel primo, (0,0) nel secondo."
:width: 100%

Lo XOR sul foglio a quadretti: i due sì stanno in angoli opposti, e i due no
negli altri due. La retta del primo foglio lascia il no di $(1,1)$ dalla parte
dei sì, quella del secondo ci lascia il no di $(0,0)$. Con qualunque altra
retta almeno un caso resta dalla parte sbagliata.
```

Si racconta spesso che fu quel libro a fermare le ricerche sulle reti neurali.
Già negli anni Sessanta, però, i fondi andavano in gran parte all'AI simbolica,
cioè ai programmi che ragionano su regole scritte a mano. I sistemi esperti,
che mettono in regole le conoscenze di uno specialista, ne sono lo sviluppo
successivo, arrivato sul mercato negli anni Ottanta.

Negli anni Settanta i fondi diminuirono poi per l'intero campo: nel Regno Unito
dopo il rapporto Lighthill del 1973, commissionato da un ente britannico che
finanziava la ricerca. Il rapporto diceva che in nessuna parte dell'AI le
scoperte avevano avuto il grande effetto promesso
{cite}`lighthill1973artificial`, e che i metodi riusciti su problemi piccoli
non reggevano su quelli veri, dove le combinazioni da esaminare diventano
troppe {cite}`russell2020artificial`. Per le reti neurali fu un lungo inverno:
fra il libro di Minsky e Papert e la ripresa trascorsero quasi vent'anni.
Quanta parte della responsabilità spetti a *Perceptrons* è ancora discusso, ma
con ogni probabilità è meno di quanto si racconti
{cite}`olazaran1996sociological`.

`````{tab} Elementare

Un neurone può tracciare soltanto una retta per il modo in cui calcola:
moltiplica ogni ingresso per il suo peso, somma i risultati, aggiunge il bias e
confronta il totale con una soglia. Prendiamo l'OR della {numref}`fig-and-or`,
che si ottiene con i due pesi uguali a $1$, il bias a zero e la soglia a
$0{,}5$. Il totale è allora la somma delle due coordinate di un punto. Vale
esattamente $0{,}5$ nei punti $(0;\,0{,}5)$, $(0{,}25;\,0{,}25)$ e
$(0{,}5;\,0)$, che non sono voti, ma punti del foglio usati per trovare la
retta. Li trovi allineati, sulla retta del disegno, insieme a tutti gli
altri punti con quel totale.

Da una parte di questa retta il totale supera la soglia e il neurone risponde
sì, dall'altra non la raggiunge e risponde no. Cambiando i pesi la retta si
inclina e cambiando il bias si sposta, ma resta sempre una retta. Nessuna
retta, però, separa i sì dello XOR dai no, e per questo un percettrone singolo
non lo imparerà mai.

`````

`````{tab} Superiore

Lo XOR associa alle quattro coppie di ingressi i seguenti valori: $(0,0)\to 0$,
$(0,1)\to 1$, $(1,0)\to 1$, $(1,1)\to 0$. Un percettrone realizza un separatore
lineare $\mathbf{w}^\top\mathbf{x}+b=0$, cioè un iperpiano, e per questo può
risolvere solo problemi **linearmente separabili**. Lo XOR non è linearmente
separabile. Poiché il gradino risponde $1$ quando $z\ge 0$, servirebbero
$\mathbf{w}$ e $b$ tali che $w_1 x_1 + w_2 x_2 + b$ risulti non negativo sui
due punti con etichetta $1$ e negativo sugli altri due. Valori con questa
proprietà non esistono (la dimostrazione, in due righe, sta nella sezione sul
{doc}`percettrone <percettrone>`).

La soluzione (disporre più neuroni in strati) era nota già allora, ma mancava
un metodo collaudato per addestrare una rete così costruita. Gli stessi Minsky
e Papert osservavano che per la macchina a più strati nessuno disponeva di un
teorema che ne garantisse l'apprendimento. Il libro contribuì a raffreddare gli
entusiasmi, e servì a giustificare la scelta già in corso di destinare le
risorse all'AI simbolica {cite}`olazaran1996sociological`.

`````

## La rinascita: la backpropagation (1986)

La soluzione era sotto gli occhi di tutti: se un neurone solo non basta, se ne
usano di più, disposti in strati. Restava però una domanda: come si correggono
i neuroni degli strati intermedi? Per i neuroni dell'ultimo strato lo sappiamo,
perché ogni esempio di addestramento è accompagnato dalla risposta giusta, che
si chiama **etichetta** (ad esempio «questa foto è un gatto»). Per i neuroni
intermedi nessuno ha indicato quale sia la risposta giusta.

A questa domanda risponde la **backpropagation** (retropropagazione
dell'errore), che David Rumelhart, Geoffrey Hinton e Ronald Williams resero
celebre nel 1986 con un articolo su *Nature*. L'algoritmo aveva dei precursori:
un calcolo all'indietro dello stesso tipo serviva già nei primi anni Sessanta a
trovare le traiettorie di volo migliori (il controllo ottimo), e il metodo
generale è nella tesi di Seppo Linnainmaa del 1970. Fu però quell'articolo a
farne lo standard. La storia completa è nella sezione sulla
{doc}`backpropagation <backpropagation>`.

`````{tab} Elementare

Un puntatore laser manda il suo raggio su una fila di specchietti, che lo fanno
rimbalzare dall'uno all'altro fino al muro. Il raggio dovrebbe arrivare su un
segno tracciato sul muro, ma il punto luminoso cade quattro centimetri più in
basso. Quali specchietti bisogna ruotare, e di quanto? L'unico errore che si
vede è quello sul muro: per gli specchietti in mezzo alla fila nessuno ha
scritto quale sia l'inclinazione giusta.

Si potrebbe procedere per prove: ruotare di poco il primo specchietto, guardare
di quanto si sposta il punto e rimettere lo specchietto com'era, poi fare lo
stesso con il secondo e con tutti gli altri. Il raggio arriva al muro in un
istante, ma ogni prova chiede di ruotare, guardare e rimettere a posto. Con
dieci specchietti è possibile, con dieci milioni no: per una sola correzione
servirebbero dieci milioni di prove.

[La backpropagation percorre la fila una volta sola, e
all'indietro]{.pt-matita}, dal muro verso il laser ({numref}`fig-specchietti`).
Comincia dall'ultimo specchietto con una domanda: se il raggio che esce da qui
devia di un grado, di quanto si sposta il punto sul muro? Più il muro è
lontano, più il punto si sposta: supponiamo che si sposti di tre centimetri.
Uno specchietto ruotato di un grado, però, devia il raggio di due gradi, perché
cambia sia l'angolo con cui il raggio arriva sia quello con cui riparte. Quindi
il punto si sposta di $3\cdot2=6$ centimetri.

È la {doc}`regola della catena </Matematica/analisi-ottimizzazione>`: quando un
effetto passa per più tappe, qui dallo specchietto al raggio e dal raggio al
muro, gli effetti delle singole tappe si moltiplicano.

Per lo specchietto precedente non si ricomincia da capo. Se il raggio che esce
da lì devia di un grado, rimbalza sull'ultimo specchietto, che resta fermo, e
ne riparte deviato ancora di un grado: i tre centimetri valgono anche per lui.
In più c'è il tratto fra i due specchietti. Se aggiunge un centimetro, ogni
grado del raggio sposta il punto di $3+1=4$ centimetri, che non hanno a che
fare con i quattro dell'errore, e ogni grado dello specchietto lo sposta di
$4\cdot2=8$. Si prosegue così fino al primo della fila, con due conti per
specchietto. Nella figura gli specchietti sono tre: se anche il tratto fra i
primi due aggiunge un centimetro, per il primo i centimetri sono $5\cdot2=10$.

```{figure} ../figures/specchietti-andata-ritorno.svg
:name: fig-specchietti
:alt: "In alto, tre specchietti in fila fanno rimbalzare un raggio laser fino al muro, dove il punto cade 4 centimetri sotto il segno. Sotto gli specchietti, i numeri calcolati al ritorno, da destra a sinistra: se il raggio devia di 1 grado il punto si sposta di 3, 4 e 5 centimetri; se a ruotare di 1 grado è lo specchietto, di 6, 8 e 10. In basso, l'ultimo specchietto: ruotato di 1 grado devia il raggio di 2 gradi, e il punto si sposta di 6 centimetri."
:width: 85%

Una fila di tre specchietti. In alto l'andata; al centro i numeri del ritorno,
che si calcolano da destra a sinistra; in basso il raddoppio visto da vicino
(gli angoli sono ingranditi).
```

Ogni specchietto ha ora il suo numero, e si può correggere: ciascuno ruota nel
verso che riavvicina il punto al segno. Chi sposta di più il punto riceve la
correzione più grande, perché a parità di rotazione rende di più. Le rotazioni
sono quindi proporzionali ai numeri $6$, $8$ e $10$: ad esempio $0{,}12$,
$0{,}16$ e $0{,}20$ gradi. Il punto si sposta di $0{,}12\cdot6=0{,}72$, di
$0{,}16\cdot8=1{,}28$ e di $0{,}20\cdot10=2$ centimetri, in tutto $4$: arriva
sul segno.

Questo funziona perché, quando si ruota di poco uno specchietto, il punto si
sposta di poco. Se invece saltasse di colpo, come il verdetto della giuria, una
rotazione piccola non lo sposterebbe affatto, oppure lo farebbe saltare.
L'uscita graduata del presidente evita questo salto: sulla soglia vale zero, e
da lì cresce insieme al totale.

In una rete al posto degli specchietti ci sono i neuroni, e al posto delle
inclinazioni i pesi. Ogni neurone, però, ha molti pesi, e il suo effetto arriva
all'uscita per molte strade, i cui contributi si sommano. Anche l'andata è un
calcolo, uno strato dopo l'altro, e il ritorno costa quanto un paio di andate;
con le prove servirebbe un'andata per ogni peso. Ogni esempio è un nuovo raggio
con il suo segno, e i numeri del ritorno valgono solo per correzioni piccole:
per questo ci si avvicina un poco alla volta, ripetendo su migliaia di
esempi. Imparano così anche i neuroni in mezzo alla rete, detti **neuroni
nascosti** soltanto perché non si affacciano né sull'ingresso né sull'uscita.

`````

`````{tab} Superiore

Definiamo una **funzione di perdita** (*loss*) derivabile
$\ell(\hat{\mathbf{y}}, \mathbf{y})$ sul singolo esempio; la sua media sugli
esempi è la loss della rete, $\mathcal{L}(\theta)$. Al gradino, che ha derivata
nulla ovunque tranne nel salto, si sostituisce un'attivazione derivabile, come
la sigmoide. Tutti i parametri $\theta$ (pesi e bias di ogni strato) si
aggiornano poi con la discesa del gradiente:

$$
\theta \leftarrow \theta - \eta\,\nabla_\theta \mathcal{L}.
$$

Il gradiente rispetto ai pesi degli strati intermedi si calcola applicando la
{doc}`regola della catena </Matematica/analisi-ottimizzazione>` strato per
strato, propagando l'errore dall'uscita verso l'ingresso. Il procedimento è
efficiente perché nessun prodotto si rifà da capo. Ogni strato riceve da quello
successivo (l'ultimo, dalla loss) un vettore con una componente per neurone: la
derivata della loss rispetto all'uscita di quel neurone. Il vettore riassume
l'effetto di tutti gli strati successivi, che quindi non si ripercorrono. Con
esso lo strato calcola i gradienti dei propri pesi e il vettore analogo da
passare allo strato precedente. Ogni strato si attraversa una volta sola, come
all'andata, e quindi [il costo di una passata all'indietro è dello stesso
ordine di quello di una passata in avanti]{.pt-matita}.

`````

## L'anatomia di un percettrone multistrato

Il modello che nasce da questa storia è il **percettrone multistrato** (MLP,
*multilayer perceptron*). L'uscita di ogni strato è l'ingresso del successivo.
Il primo strato, da cui entrano i dati, si chiama **strato di input**, e
l'ultimo, che produce la risposta, si chiama **strato di output**. Gli strati
intermedi sono gli **strati nascosti** ({numref}`fig-percettrone-multistrato`).
Nella figura ogni collegamento è un peso e ogni cerchio, tranne i tre
dell'ingresso, è un neurone.

```{figure} ../figures/percettrone-multistrato.svg
:name: fig-percettrone-multistrato
:alt: Diagramma di un percettrone multistrato con tre nodi di input, quattro nodi nello strato nascosto e due nodi di output, tutti collegati tra strati adiacenti.
:width: 85%

Un percettrone multistrato: lo strato di input (3 valori) passa i dati a uno
strato nascosto (4 neuroni), che a sua volta alimenta lo strato di output (2
neuroni). L'informazione va da sinistra a destra.
```

Nessuna formula stabilisce quanti strati nascosti usare, né quanti neuroni
mettere in ciascuno: la struttura 3-4-2 della figura è un esempio, e nella
pratica questi numeri si scelgono per tentativi. La scelta conta, perché quando
si aggiungono strati cambia la forma del confine con cui la rete separa i casi
({numref}`fig-confini-multistrato`).

```{figure} ../figures/reti-multistrato.svg
:name: fig-confini-multistrato
:alt: "Tre riquadri sugli stessi quattro punti, due pieni e due vuoti. Con un solo neurone il confine fra i due gruppi è una riga dritta. Con uno strato nascosto diventa una regione triangolare, ottenuta combinando tre righe. Con più strati le regioni si compongono in una figura chiusa a venti lati, che da lontano sembra una curva ma conserva gli spigoli."
:width: 100%

Gli stessi quattro punti, separati da tre confini diversi. Un neurone solo li
separa con una retta, uno strato nascosto combina più rette in una regione
chiusa, e con altri strati il bordo acquista molti lati.
```

I quattro punti della figura sono un caso più facile dello XOR, perché basta
una sola retta a separarli. Per lo XOR ne occorrono due, per esempio parallele,
con i casi $(0,1)$ e $(1,0)$ nella striscia in mezzo, come mostra la
{doc}`sezione sul percettrone <percettrone>`. [Per quanto lo si addestri, un
neurone solo non basta: serve uno strato nascosto]{.pt-matita}. Dal primo
riquadro al secondo la rete acquista la capacità di chiudere il confine: una
retta sola non si chiude mai, due che si incrociano delimitano uno spicchio, e
tre un triangolo.

Nel passaggio dal secondo riquadro al terzo, invece, la rete non acquista
capacità nuove: a un contorno come quello del terzo riquadro si arriverebbe
anche con un solo strato nascosto, purché contenga un numero abbastanza grande
di neuroni. Per certe forme, però, quel numero diventa così grande da essere
impraticabile, mentre con due o tre strati bastano molti meno neuroni. È una
delle ragioni per cui le reti si costruiscono profonde.

`````{tab} Elementare

Lo strato di input non calcola nulla: è la porta da cui entrano i dati, che
nella rete della figura sono tre numeri. Gli strati nascosti sono la fabbrica,
dove ogni neurone combina ciò che riceve e passa allo strato successivo un
risultato più elaborato.

In una rete che guarda fotografie, ad esempio, i neuroni del primo strato
nascosto reagiscono a elementi molto semplici, come il bordo fra una zona
chiara e una scura o una macchia di colore. Quelli del secondo combinano questi
bordi e reagiscono a un angolo o a un cerchietto; negli strati successivi si
arriva a un occhio, a un muso, a una faccia intera. Nessuno ha insegnato ai
neuroni a che cosa reagire: questa suddivisione del lavoro nasce
dall'addestramento.

Lo strato di output raccoglie questi risultati e produce la risposta. Nella
rete della figura ha due neuroni, e quindi dà due numeri. Se si devono
distinguere i gatti dai cani, per esempio, il primo può dire quanto la rete è
convinta di vedere un gatto, e il secondo un cane.

Con abbastanza neuroni il confine che la rete traccia fra i sì e i no può
prendere qualunque forma, anche quella di una macchia irregolare, con la
precisione che si vuole. È dimostrato che dei pesi capaci di tracciarlo
esistono, ma non quali siano: bisogna cercarli con l'addestramento, e niente
assicura che alla fine si trovino.

Tutto questo vale però a una condizione: fra uno strato e l'altro deve avvenire
un'operazione che non sia soltanto moltiplicare e sommare, per esempio il
confronto con la soglia. Se ogni strato si limitasse a moltiplicare e sommare,
dieci strati uno dopo l'altro darebbero lo stesso risultato di uno solo, e la
pila non servirebbe a niente. Allo stesso modo, moltiplicare per $2$ e poi per
$3$ è come moltiplicare per $6$.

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
esempio softmax). L'indice in alto fra parentesi quadre è il numero dello
strato, contato dal primo strato nascosto; le parentesi tonde servono a
distinguere gli esempi, come in $\hat{y}^{(i)}$.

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
essere ampio lo strato, e nel caso peggiore il numero di neuroni è proibitivo.
Consideriamo un'attivazione non polinomiale e liscia, cioè derivabile infinite
volte, come la sigmoide. Per approssimare a meno di $\varepsilon$ ogni funzione
di $n$ variabili con $s$ derivate limitate basta un numero di neuroni
dell'ordine di $\varepsilon^{-n/s}$ {cite}`mhaskar1996neural`. Se si chiede
anche che i pesi dipendano con continuità dalla funzione da approssimare, un
numero di quest'ordine è necessario {cite}`devore1989optimal`. È un numero
esponenziale in $n$, e per una funzione generica è fuori portata già quando
l'ingresso è un'immagine piccola.

Il caso peggiore non riguarda però tutte le funzioni. Barron
{cite}`barron1993universal` mostra che per una classe di funzioni abbastanza
regolari il numero di neuroni che basta per un dato errore non esplode con il
numero di ingressi. Sono le funzioni in cui il modulo della trasformata di
Fourier ha primo momento finito $C_f$: $k$ neuroni sigmoidali danno allora un
errore quadratico dell'ordine di $C_f^2/k$, senza alcun termine esponenziale in
$n$. Il vantaggio si perde però quando è $C_f$ a esplodere: anche $C_f$ dipende
da $n$, e spesso cresce in modo esponenziale.

In ogni caso la non linearità $g$ è essenziale: senza di essa due strati
lineari equivarrebbero a uno solo.

Se un solo strato nascosto può bastare, perché aggiungerne altri, come nella
{numref}`fig-confini-multistrato`? La risposta viene dai **teoremi di
separazione** fra reti profonde e reti meno profonde. Ciascuno costruisce una
funzione che alle prime richiede un numero polinomiale di neuroni, e alle
seconde, anche solo per approssimarla, un numero esponenziale.

Telgarsky {cite}`telgarsky2016benefits` lo mostra con funzioni di una variabile
dal grafico a dente di sega, quindi lineari a tratti. Per ogni intero $L$, una
di queste funzioni si calcola con un numero di strati dell'ordine di $L^3$ e
pochi neuroni per strato, mentre per approssimarla con al più $L$ strati serve
un numero di neuroni almeno dell'ordine di $2^L$. Eldan e Shamir
{cite}`eldan2016power` ottengono un risultato analogo in $n$ dimensioni per la
minima differenza di profondità possibile: esiste una funzione per cui a due
strati nascosti basta una larghezza polinomiale in $n$, mentre a uno solo,
anche per approssimarla, ne serve una esponenziale in $n$.

La conseguenza pratica è che per certe funzioni aggiungere strati costa molto
meno che allargarli. I teoremi, però, dimostrano soltanto che funzioni simili
esistono, costruendole appositamente: non dicono che il vantaggio valga per
ogni compito.

Nel terzo riquadro il confine ha gli spigoli perché con la ReLU la rete è
lineare a tratti, e il confine resta un poligono, che con gli strati acquista
lati. È curvo in senso proprio solo con attivazioni che non siano lineari a
tratti, come la sigmoide o la tangente iperbolica.

`````

## Neurone, attivazione, loss, backpropagation

Questi quattro elementi sono approfonditi nel resto del capitolo. Il neurone
singolo e la regola con cui impara sono nella sezione sul {doc}`percettrone
<percettrone>`, l'operazione fra uno strato e l'altro in quella sulle
{doc}`funzioni di attivazione <funzioni-attivazione>`. La misura dell'errore,
che dipende dal tipo di risposta richiesta, è nella sezione sulla {doc}`loss
<da-dove-viene-la-loss>`. Quella sulla {doc}`backpropagation <backpropagation>`
spiega come si calcola l'effetto di ogni peso sulla loss, che serve alla
{doc}`discesa del gradiente </Matematica/analisi-ottimizzazione>` per
correggere i pesi a piccoli passi.

Restano due scelte pratiche, riprese nella sezione su {doc}`ottimizzazione e
regolarizzazione </DeepLearning/ottimizzazione-regolarizzazione>`: da quali
valori far partire i pesi, e come impedire che una rete impari a memoria gli
esempi che ha visto e sbagli sui casi nuovi.

Tutto ciò che viene dopo (la visione artificiale, il linguaggio, i modelli che
generano immagini e testo) è fatto degli stessi elementi. Cambiano le
architetture, cioè i modi di combinarli.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il neurone artificiale prende dal neurone vero *una sola idea*: sommare dei
  segnali, dando a ciascuno un'importanza diversa, e decidere.
- McCulloch e Pitts, nel 1943, descrivono il neurone come una semplice regola
  di calcolo; Rosenblatt, nel 1958, lo fa *imparare*: gli mostri degli esempi,
  e lui corregge i propri pesi.
- Un neurone solo sa dividere i casi soltanto con una retta, e per lo XOR una
  retta che li divida non esiste: nel 1969 il libro di Minsky e Papert lo
  ricorda a tutti.
- Mancava anche un metodo collaudato per correggere i neuroni nascosti. Lo
  fornisce la backpropagation, resa celebre nel 1986.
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
  ingressi pesati e decidere.
- McCulloch e Pitts {cite}`mcculloch1943logical` formalizzano il neurone;
  Rosenblatt {cite}`rosenblatt1958perceptron` lo fa *imparare* con il
  percettrone.
- Un percettrone singolo è un classificatore lineare e non risolve lo XOR. Il
  limite era già noto quando uscì *Perceptrons* {cite}`minsky1969perceptrons`.
- La backpropagation (Rumelhart, Hinton, Williams, 1986) rende
  addestrabili gli strati nascosti: è la rinascita del campo.
- Un MLP mette in sequenza input → strati nascosti → output, alternando
  trasformazioni lineari e non linearità. Il teorema di approssimazione
  universale garantisce l'esistenza dei pesi giusti per ogni attivazione non
  polinomiale (continua a tratti e localmente limitata); non garantisce che la
  discesa del gradiente li trovi, né dice quanti neuroni servano.
```

`````
