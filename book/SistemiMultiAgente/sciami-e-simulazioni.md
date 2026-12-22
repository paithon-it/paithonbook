---
titolo_ricerca: "Intelligenza di sciame: formiche e particelle"
descrizione: "Come molti agenti semplici risolvono problemi senza un
  coordinatore: le formiche e l'evaporazione, la memoria nell'ambiente e lo
  sciame di particelle."
---
# Sciami e simulazioni: molti semplici invece di pochi intelligenti

Gli storni sopra Termini non stanno risolvendo nessun problema: volano. La
regola dei sei o sette vicini serve a farli restare uniti sopra il posatoio,
non a calcolare qualcosa. Quello spettacolo suggerisce però a un informatico
una domanda antica e precisa: se una regola locale così elementare basta a
tenere in volo migliaia di uccelli, può bastare anche a risolvere un problema?

Per una trentina d'anni la risposta a questa domanda ha occupato una parte
rilevante della ricerca multi-agente. Prima che «agente» volesse dire un
modello di linguaggio con un foglio di istruzioni, in buona parte di quella
letteratura un agente era una particella governata da tre righe di aritmetica.

Gli agenti costruiti su un modello di linguaggio sono partecipanti costosi e
loquaci: per questo, a proposito del costo del coordinamento e dei protocolli,
si è misurato quanto testo si fanno rileggere a vicenda e si è messo ordine
nei loro messaggi. Con gli sciami la situazione si ribalta:
nelle formiche, nelle particelle e negli algoritmi genetici i partecipanti sono
centinaia, non costano quasi niente, non ragionano e non si scrivono messaggi.
Nelle società simulate tornano gli agenti linguistici, e l'oggetto di
studio diventa la società che formano.

In tutti questi casi l'idea comune resta quella dell’{doc}`apertura <overview>`:
molte unità quasi banali, nessun controllore centrale, e una soluzione che
emerge dall'interazione, invece di essere calcolata da qualcuno.

## Le formiche del Politecnico

L'idea nasce da una domanda di etologia. Le formiche sono animali quasi ciechi,
eppure trovano il cammino più breve fra il formicaio e una fonte di cibo,
senza vederlo e senza che nessuna di loro lo conosca: come ci riescono? Alla
domanda rispondono per primi gli etologi, con esperimenti sulle formiche vere;
nel 1991 a Parigi, in un articolo di convegno di Alberto Colorni, Marco Dorigo
e Vittorio Maniezzo, la loro risposta si traduce in un algoritmo. Nel 1992
l'algoritmo diventa la tesi di dottorato di Dorigo al Politecnico di Milano, e
nel 1996 l'articolo di rivista che tutti citano {cite}`dorigo1996ant`.

Quel lavoro è il capostipite di una famiglia di algoritmi nata in
un'università italiana, l’**ottimizzazione a colonia di formiche** (*ant colony
optimization*). Il problema su cui gli autori la mettono alla prova è il
**commesso viaggiatore**: date alcune città e le distanze fra loro, trovare il
giro più corto che le visiti tutte una volta sola e torni al punto di partenza.

Il problema è facile da enunciare e difficilissimo da risolvere. È
NP-difficile, e con $n$ città i giri possibili sono $(n-1)!/2$: 181.440 con
dieci città, circa sessanta milioni di miliardi con venti. Per questo è uno dei
problemi più studiati che esistano.

Il meccanismo biologico funziona così. Una formica che cammina deposita per
terra una sostanza, il **feromone**, e una formica che incontra una traccia già
depositata tende a seguirla e, seguendola, la rinforza con il proprio
feromone. Il modello matematico traduce questo comportamento in due regole: una
per scegliere la strada, l'altra per rinforzarla.

`````{tab} Elementare

Due strade portano allo stesso cibo, e una è lunga il doppio dell'altra; le
formiche camminano tutte alla stessa velocità. All'inizio nessuna sa niente, e
le formiche si dividono a caso: metà prende una strada, metà l'altra.

Adesso guarda l'orologio. Se il giro sulla strada corta dura dieci minuti e
quello sulla strada lunga venti, in un'ora una formica percorre la strada corta
sei volte, mentre una formica sulla strada lunga la percorre tre volte. Le
formiche sono tante su una strada quante sull'altra, e ciascuna lascia la
stessa quantità di feromone a ogni passaggio: sulla strada corta se ne accumula
il doppio. Le formiche che arrivano dopo trovano da una parte una traccia
doppia, la seguono con probabilità maggiore e depositano altro feromone proprio
lì.

Nessuna formica ha misurato le due strade, né le ha confrontate. La strada
corta prevale perché la si percorre più spesso, e la si percorre più spesso
perché è corta: [è il tempo a misurare le strade, al posto di un
cervello]{.pt-matita}.

Le formiche del computer ottengono lo stesso effetto più in fretta.
Invece di lasciare sempre la stessa quantità di feromone e aspettare che sia il
tempo a contare i passaggi, ciascuna completa un giro e solo alla fine
lascia la sua traccia, tanto più abbondante quanto più corto è stato il giro:
chi ha percorso un giro lungo il doppio ne lascia la metà. Così la strada corta
riceve il doppio della traccia in una volta sola, senza bisogno di molti
passaggi.

La formica del computer, poi, non è del tutto cieca. Con due sole strade che
spariscono dietro l'angolo la vista non aiuta, perché dall'imbocco non si vede
quale delle due sia più lunga; ma quando il giro passa per molte città, a ogni
tappa la formica guarda anche quale città è più vicina, e mette a confronto ciò
che vede con ciò che le altre formiche hanno lasciato per terra. Se guardasse
solo la distanza, sceglierebbe di preferenza la città più vicina, senza tenere
conto di ciò che hanno trovato le altre; se seguisse solo la traccia, saprebbe
tutto delle altre formiche e niente del terreno.

`````

`````{tab} Superiore

Ciascuna formica della colonia costruisce una soluzione un passo alla volta.
Una formica $k$ che si trova sul nodo $i$ sceglie il nodo successivo $j$ con
probabilità

$$
p_{ij}^{k} \;=\; \frac{\tau_{ij}^{\alpha}\;\eta_{ij}^{\beta}}
{\displaystyle\sum_{l \,\in\, \mathcal{A}_k} \tau_{il}^{\alpha}\;\eta_{il}^{\beta}},
\qquad j \in \mathcal{A}_k,
$$

dove $\tau_{ij}$ è la quantità di feromone sull'arco $(i,j)$ ed $\eta_{ij}$ è
la **visibilità** (*visibility*), cioè l'inverso della lunghezza dell'arco
($\eta_{ij} = 1/d_{ij}$ nel commesso viaggiatore, e senza alcun legame con il
tasso di apprendimento $\eta$ della discesa del gradiente). L'insieme
$\mathcal{A}_k$ contiene i nodi che la formica $k$ non ha ancora visitato;
quelli già visitati stanno in una lista di nodi proibiti, che le impedisce di
tornare dove è già passata e garantisce così che il giro sia ammissibile.
Infine gli esponenti $\alpha, \beta \ge 0$ stabiliscono il peso relativo dei
due termini.

La regola di scelta realizza quindi un compromesso fra l'esperienza collettiva
($\tau$, che dice quante formiche sono passate per quell'arco e con quale
esito) e un'euristica locale ($\eta$, che dice quanto è vicino il nodo
successivo). I due casi estremi chiariscono il ruolo dei due termini. Se
$\alpha = 0$ il feromone esce dal calcolo e rimane un algoritmo goloso
stocastico, cioè una colonia di formiche che non comunicano fra loro; se
$\beta = 0$ rimane solo ciò che le altre formiche hanno depositato, senza
alcuna informazione sul problema.

Il rinforzo avviene quando il giro è completo, ed è proporzionale alla qualità
della soluzione costruita:

$$
\Delta\tau_{ij} \;=\; \sum_{k=1}^{m} \Delta\tau_{ij}^{k},
\qquad
\Delta\tau_{ij}^{k} \;=\;
\begin{cases}
Q / L_k & \text{se la formica } k \text{ ha usato l'arco } (i,j),\\[2pt]
0 & \text{altrimenti,}
\end{cases}
$$

dove $m$ è il numero di formiche della colonia, $L_k$ è la lunghezza del giro
completo costruito dalla formica $k$ e $Q$ è una costante di scala
dell'algoritmo, la cui influenza nel lavoro originale è trascurabile (nessun
rapporto con il valore-azione $Q$ del Reinforcement Learning).

Il quoziente $Q/L_k$ è ciò che distingue questa versione (*ant-cycle*) dalle
altre due che gli autori provano e scartano. In quelle la formica deposita
feromone a ogni passo, senza aspettare la fine del giro: una quantità fissa
(*ant-density*), oppure una quantità inversamente proporzionale alla lunghezza
del singolo arco (*ant-quantity*). Entrambe usano solo informazione locale,
e infatti danno risultati peggiori: chi ha completato un giro corto deve
lasciare più feromone di chi ne ha completato uno lungo, e per saperlo occorre
che il giro sia finito. Con il deposito a fine giro [la traccia non
registra il traffico, registra il merito]{.pt-matita}.

Nell'articolo del 1996 i valori migliori per questa versione sono
$\alpha = 1$, $\beta = 5$, $Q = 100$ e una persistenza di $0{,}5$ (la frazione
di traccia che resta da un'iterazione all'altra), con tante formiche quante
sono le città, $m = n$. Ogni iterazione della colonia ha complessità
$O(m\,n^2)$, perché ciascuna delle $m$ formiche compie $n$ scelte fra al più
$n$ candidati.

Nelle varianti successive, come il MAX-MIN Ant System
{cite}`stutzle2000maxmin`, deposita feromone solo la formica migliore, e le
tracce restano confinate in un intervallo $[\tau_{\min}, \tau_{\max}]$. Per
questa famiglia si dimostra che la probabilità di trovare almeno una volta il
giro ottimo tende a uno, ma senza alcun limite sul tempo necessario
{cite}`stutzle2002convergence`.

`````

L'accumulo del feromone si vede nel tempo: la {numref}`fig-formiche-feromone`
mostra sei iterazioni della colonia sulle due strade, che si ispessiscono man
mano che il feromone si deposita.

```{figure} ../figures/formiche-feromone.svg
:name: fig-formiche-feromone
:alt: "Il formicaio a sinistra e il cibo a destra, uniti da due strade: una lunga che sale in alto e una corta che passa in basso. Iterazione dopo iterazione entrambe si ispessiscono, perché su entrambe passano formiche, ma la corta molto più in fretta, e il divario fra le due cresce. Il contatore sotto dice quante formiche su cento scelgono la corta: si parte da cinquanta e si arriva a ottantadue."
:width: 88%

Sei iterazioni della colonia sulle due strade: lo spessore di ciascuna è il
feromone che ci si è accumulato sopra. Si parte in parità, cinquanta e
cinquanta, e si finisce con l'ottantadue per cento delle formiche sulla strada
corta. I numeri non sono disegnati a occhio, ma calcolati per la figura con le
sole due regole del modello: si sceglie la strada in proporzione al feromone
che vi si trova, e si lascia feromone in proporzione a quanto è stato buono il
giro. Il modello della figura non ha evaporazione: il feromone si accumula
e non svanisce.
```

Nella figura vanno osservati due aspetti, e il secondo conta più del primo.

Il primo è il momento in cui la quota di formiche cambia di più. Su cento
formiche, quelle che scelgono la strada corta partono da cinquanta e
diventano, iterazione dopo iterazione, sessantasei, settantatré,
settantasette, ottanta, ottantadue. Il salto più grande è il primo, di sedici
punti, contro i sette del secondo e i quattro del terzo.

Il primo salto avviene quando le due strade sono ancora percorse dallo stesso
numero di formiche, per cui la differenza dipende solo da quanto feromone
ciascuna formica lascia alla fine del giro. Poiché un giro è lungo la metà
dell'altro, chi percorre il giro corto lascia il doppio del feromone. Da quel
momento il vantaggio si rinforza da sé.

Il secondo aspetto è che anche la strada lunga si ispessisce. Il meccanismo ha
qui un difetto, che la figura riproduce fedelmente: finché le formiche
passano, il feromone si accumula su entrambe le strade e non se ne va più. A
crescere è il *divario* fra le due tracce, e non si arriva mai a una strada
marcata accanto a una strada senza traccia.

## L'evaporazione è l'esplorazione

Il meccanismo del feromone sa premiare ma non sa dimenticare, e ha lo stesso
difetto di molti sistemi che si alimentano da sé.

Il feromone attira le formiche, le formiche depositano feromone e il feromone
attira altre formiche. Questo circuito prende il nome di **retroazione
positiva** (*positive feedback*): senza un freno, la traccia cresce senza
limite proprio dove è già più forte. Di conseguenza la prima strada trovata per
caso diventa la più battuta, la più battuta diventa l'unica, e la colonia si
fossilizza su una soluzione che non ha alcun motivo di essere buona.
L'articolo chiama questa situazione **comportamento di stagnazione**
(*stagnation behavior*): tutte le formiche percorrono lo stesso giro, e nessuna
cerca più niente.

Il rimedio è l'evaporazione: il feromone, col passare del tempo, svanisce.

`````{tab} Elementare

Ogni sera metà del feromone evapora. Una strada che continua a essere usata non
se ne accorge, perché ogni giorno riceve un deposito nuovo. Una strada che per
un po’ è stata la migliore, e poi non lo è più, sbiadisce in fretta: se la
traccia valeva cento, nelle cinque sere successive scende a cinquanta,
venticinque, dodici e mezzo, poco più di sei, poco più di tre. Dopo una
settimana è sotto l'uno per cento, come se non fosse mai esistita, e le
formiche tornano a cercare altrove.

La regola della metà per sera stabilisce anche quanto dura la memoria del
gruppo. Una strada battuta tutti i giorni non accumula feromone all'infinito:
si assesta sul doppio del deposito giornaliero, perché a quel livello il
deposito della sera compensa esattamente ciò che è evaporato. In pratica il
gruppo ricorda gli ultimi due giorni: il deposito di ieri pesa la metà di
quello di oggi, e quello di tre sere fa un ottavo.

Questa dimenticanza sembra una perdita, ma è la risorsa più preziosa
dell'algoritmo. [Senza evaporazione la memoria del gruppo è
definitiva]{.pt-matita}: la prima strada scoperta per caso resta per sempre la
più marcata, e nessuna formica avrà mai occasione di scoprire quella dietro
l'angolo.

All'estremo opposto, se ogni sera sparisse tutto il feromone dei giorni
precedenti, la mattina resterebbe solo la traccia del giorno appena
finito: niente si accumulerebbe più, e la colonia ricomincerebbe ogni volta
quasi da capo. Con la metà per sera la memoria dura abbastanza da
essere utile, ma non tanto da bloccare la ricerca.

`````

`````{tab} Superiore

Consideriamo l'aggiornamento della traccia, nella convenzione oggi standard:

$$
\tau_{ij} \;\leftarrow\; (1-\rho)\,\tau_{ij} \;+\; \Delta\tau_{ij},
\qquad \rho \in (0, 1],
$$

dove $\rho$ è il **tasso di evaporazione** (*evaporation rate*), cioè la
frazione di feromone che sparisce a ogni ciclo, indipendentemente dal
comportamento delle formiche. Sulla notazione servono due avvertenze.
Nell'articolo del 1996 la stessa lettera indica la *persistenza*, e
l'aggiornamento è scritto $\tau \leftarrow \rho\,\tau + \Delta\tau$, con
$1-\rho$ nel ruolo dell'evaporazione: la legge è la stessa, espressa con il
parametro complementare, e la letteratura successiva ha invertito la
convenzione. Inoltre $\rho$ assume qui il terzo significato all'interno del
capitolo, dopo la densità dello stormo e la correlazione fra votanti; sono
notazioni consolidate nei rispettivi campi, e in questa sezione vale quella
locale.

Sviluppando la ricorsione si ottiene un'espressione esplicita della traccia:

$$
\tau_{ij}(t) \;=\; (1-\rho)^{\,t}\,\tau_{ij}(0) \;+\;
\sum_{s=1}^{t} (1-\rho)^{\,t-s}\;\Delta\tau_{ij}(s),
$$

cioè una somma delle qualità recenti di quell'arco, con pesi che decadono
esponenzialmente. Si tratta di una media mobile esponenziale moltiplicata per
$1/\rho$, che è la somma dei pesi, e per questo il punto fisso vale
$\Delta/\rho$ e non $\Delta$. Il primo addendo viene dalla traccia iniziale,
piccola, positiva e uguale su tutti gli archi, il cui contributo si spegne da
sé nei primi cicli.

Ne seguono due conseguenze quantitative. La prima è che la traccia non
diverge: se un arco riceve un deposito costante $\Delta$ a ogni ciclo, la
serie geometrica converge al punto fisso $\tau^{\ast} = \Delta/\rho$, che con
$\rho = 0{,}5$ vale il doppio di un singolo deposito. La seconda è che, poiché
la somma dei pesi è $1/\rho$, la quantità $1/\rho$ è l'orizzonte di memoria
in cicli.

Nei due casi estremi il comportamento degenera. Con $\rho$ vicino a zero [la
colonia ricorda tutto e si fossilizza sul primo ottimo locale]{.pt-matita}; con
$\rho$ vicino a uno ricorda soltanto l'ultimo ciclo, e ricomincia ogni volta
quasi da capo.

Il valore che gli autori trovano migliore per questa variante sta a metà,
$\rho = 0{,}5$, cioè un orizzonte di due cicli; è anche l'unico valore che
resta lo stesso nelle due convenzioni, proprio perché sta in mezzo. La
motivazione che ne danno riassume in una frase il compromesso fra
esplorazione e sfruttamento: l'algoritmo ha bisogno di poter
dimenticare parte dell'esperienza passata per sfruttare l'informazione globale
che sta arrivando in quel momento.

`````

## La memoria non sta negli individui

Le formiche artificiali non si scambiano nemmeno un messaggio, eppure si
coordinano, ed è questo a fare dello sciame un sistema multi-agente e non
soltanto un metodo di ottimizzazione. Le formiche non si conoscono, non hanno
un nome e non sanno nemmeno quante sono: ciascuna conosce le altre soltanto
attraverso le tracce che trova per terra. In altri termini, [la loro
esperienza è diventata una proprietà fisica dell'ambiente]{.pt-matita}, e la
traccia sopravvive alle singole formiche che l'hanno lasciata.

Gli autori lo dicono con una frase che potrebbe stare in un manuale di sistemi
distribuiti: nell'Ant System le formiche comunicano modificando una struttura
dati globale. È lo stesso schema della lavagna condivisa di Hearsay-II,
incontrata nella {doc}`sezione sulle topologie <topologie>`, ed è la
stigmergia, cioè il coordinamento attraverso le tracce lasciate in uno spazio
comune, invece che attraverso messaggi diretti.

Con la lavagna tornano anche i suoi pregi e i suoi difetti. Aggiungere una
formica non obbliga a modificarne nessun'altra, perché nessuna sa che le altre
esistono, e al centro c'è qualcosa che conserva, non qualcuno che decide.
D'altra parte si perde l'informazione su chi ha fatto che cosa: il feromone su
una strada è un numero, e un numero non dice chi ce l'ha messo.

Per gli agenti di oggi il paragone è meno metaforico di quanto sembri. Una
squadra di agenti che si coordina lasciando file in una cartella condivisa, o
note in un documento che tutti possono leggere e riscrivere, procede allo
stesso modo: gli agenti non si scrivono messaggi, ma modificano uno spazio
comune e reagiscono allo stato in cui lo trovano.

Cambia la dimensione di ciò che si scrive (il feromone è un numero, una nota è
un paragrafo), ma i problemi da risolvere sono gli stessi: che cosa succede se
due agenti scrivono nello stesso momento, come si tiene traccia di chi ha
scritto che cosa, e che cosa fa dimenticare allo spazio comune ciò che non
serve più. Le formiche risolvono l'ultimo problema per costruzione, con
l'evaporazione; una cartella di file può soltanto crescere.

## Lo sciame di particelle

Il secondo algoritmo classico di questo filone nasce in un ambito del tutto
diverso, e la sua origine riporta direttamente agli stormi. Nel 1995, alla
International Conference on Neural Networks di Perth, James Kennedy e Russell
Eberhart presentano l’**ottimizzazione a sciame di particelle** (*particle
swarm optimization*, PSO) {cite}`kennedy1995particle`. La formazione dei due
autori spiega in parte questa origine: uno era uno psicologo sociale, l'altro
un ingegnere elettrotecnico. Erano partiti dal tentativo di simulare uno
stormo, ispirandosi ai *boids* di Reynolds {cite}`reynolds1987flocks` e ai
modelli di volo coordinato di Heppner e Grenander, e si sono accorti che quella
simulazione, se le si toglievano i pezzi giusti, risolveva problemi.

La parte più istruttiva del racconto è l'elenco dei pezzi tolti. Il primo a
cadere è la «pazzia» (*craziness*), cioè il rumore aggiunto a mano per rendere
credibile il volo: non serviva. Poi cade l'allineamento, per cui ogni agente
copiava la velocità del compagno più vicino (è l'allineamento dei boids,
ridotto a un solo vicino): senza di esso, osservano gli autori,
l'ottimizzazione procede perfino un po’ più in fretta, e quello che resta non è
più uno stormo ma uno sciame. Rimangono soltanto due attrazioni: una verso il
punto migliore che ciascuna particella ha trovato finora, l'altra verso il
punto migliore trovato dal gruppo.

`````{tab} Elementare

Un gruppo di persone cerca il punto più basso di una valle immersa nella
nebbia. Ciascuno vede solo dove mette i piedi e può misurare la quota nel
punto in cui si trova, ma nessuno ha una mappa.

Ciascuno ricorda un solo punto, il più basso in cui è passato *lui*, e ne
conosce solo un altro: il più basso in cui è passato *qualcuno*, che viene
gridato a tutti. (Se invece ciascuno sentisse soltanto i due compagni che gli
stanno accanto, la notizia passerebbe di bocca in bocca e arriverebbe più
tardi.) A ogni passo ciascuno si sposta un po’ verso il proprio ricordo e un
po’ verso quello del gruppo, e quanto sia grande quel «po’» lo decide il caso:
a volte il richiamo lo porta appena oltre il punto, a volte lo lascia a mezza
strada, e in media, con le regolazioni che si usano di solito, lo porta a tre
quarti della strada.

Infine ciascuno prosegue in parte nella direzione in cui stava già andando,
perché ha una sua velocità e non si ferma di colpo.

[Quest'ultima spinta sembra un dettaglio, ma è quella che fa funzionare
tutto]{.pt-matita}. Se ciascuno andasse solo dove è richiamato, finirebbe fermo
sul punto migliore conosciuto, insieme a tutti gli altri: più gli si avvicina,
più il richiamo si accorcia, finché non lo muove più. Poiché però arriva in
movimento, supera il punto, va a guardare un po’ più in là, e ogni tanto scopre
che più in là si scende ancora. Gli autori hanno provato a togliere questa
inerzia, e il metodo ha smesso di trovare i punti più bassi: senza quella
spinta il gruppo finisce per fermarsi dove sta già puntando, e se appena oltre
si scende ancora è più difficile che qualcuno lo scopra.

`````

`````{tab} Superiore

Ogni particella $i$ è descritta da una coppia posizione-velocità
$(\mathbf{x}_i, \mathbf{v}_i)$ nello spazio delle soluzioni. Entrambe sono
vettori, come indica il grassetto, e tutto ciò che segue si applica componente
per componente. L'aggiornamento consiste in due assegnazioni, ripetute a ogni
passo:

$$
\mathbf{v}_i \;\leftarrow\; w\,\mathbf{v}_i
\;+\; c_1\, \mathbf{r}_1 \odot (\mathbf{p}_i - \mathbf{x}_i)
\;+\; c_2\, \mathbf{r}_2 \odot (\mathbf{g} - \mathbf{x}_i),
\qquad
\mathbf{x}_i \;\leftarrow\; \mathbf{x}_i + \mathbf{v}_i,
$$

dove $\mathbf{p}_i$ è la posizione migliore visitata dalla particella $i$
(l'addendo che la contiene è il termine *cognitivo*), $\mathbf{g}$ è la
migliore visitata dall'intero sciame (il suo addendo è il termine *sociale*),
$\mathbf{r}_1$ e $\mathbf{r}_2$ sono vettori di numeri casuali uniformi in
$[0,1]$, estratti di nuovo a ogni passo, $\odot$ è il prodotto componente per
componente, e $c_1$, $c_2$ e l’**inerzia** $w$ (*inertia weight*) sono scalari
che regolano l'intensità delle tre spinte. I tre addendi rappresentano,
nell'ordine, la direzione in cui la particella si stava già muovendo,
l'attrazione verso la sua posizione migliore e l'attrazione verso la posizione
migliore dello sciame.

Due precisazioni riguardano la storia dei coefficienti. Nella formulazione del
1995 il peso $w$ non compare: la velocità precedente entra con coefficiente
unitario. Shi ed Eberhart introducono l'inerzia come parametro regolabile nel
1998 {cite}`shi1998modified`, perché $w$ grande favorisce l'esplorazione e $w$
piccolo la convergenza. Anche il valore originale $c_1 = c_2 = 2$ ha una
ragione precisa: moltiplicando per $2$ un numero uniforme in $[0,1]$ si ottiene
un fattore di media $1$, per cui ciascuna delle due spinte, in media, porta la
particella sul proprio attrattore, e quindi circa una volta su due glielo fa
superare.

Il sorpasso è voluto: gli autori osservano che, se si toglie il termine della
velocità precedente, che nel 1995 chiamano *momentum* (cioè se la velocità
viene sostituita invece che corretta), l'algoritmo diventa inefficace nella
ricerca degli ottimi globali. È la stessa ragione per cui le formiche hanno
bisogno dell'evaporazione, espressa in forma meccanica: [un sistema che va solo
dove è già andato bene smette di cercare]{.pt-matita}.

La stabilità dell'aggiornamento ammette un'analisi in forma chiusa
{cite}`clerc2002particle`. Con $\varphi = c_1 + c_2 > 4$ e il fattore di
costrizione

$$
\chi = \frac{2}{\bigl|\,2 - \varphi - \sqrt{\varphi^2 - 4\varphi}\,\bigr|},
$$

l'aggiornamento $\mathbf{v}_i \leftarrow \chi\,[\mathbf{v}_i + c_1\mathbf{r}_1
\odot (\mathbf{p}_i - \mathbf{x}_i) + c_2\mathbf{r}_2 \odot (\mathbf{g} -
\mathbf{x}_i)]$ mantiene limitate le traiettorie e le fa convergere, nel
modello semplificato che l'analisi studia (attrattori fermi, nessuna componente
casuale), a un punto compreso fra $\mathbf{p}_i$ e $\mathbf{g}$, che non è
necessariamente un ottimo. Con $\varphi = 4{,}1$ si ottiene $\chi \approx
0{,}7298$, cioè, nella forma con l'inerzia, $w \approx 0{,}73$ e due
coefficienti pari a $2{,}05\,\chi \approx 1{,}50$; con $w = 1$ e senza
costrizione, invece, le velocità crescono senza limite.

Il termine sociale, infine, dipende dalla topologia del vicinato, cioè da
quali particelle ciascuna ascolta. Se $\mathbf{g}$ è unico per tutto lo sciame,
ogni particella legge la stessa memoria, come attorno a una lavagna; se si usa
il migliore $\mathbf{l}_i$ del solo vicinato di $i$ (ad esempio le due
particelle adiacenti su un anello), l'informazione si propaga a velocità
finita. Un numero maggiore di collegamenti accelera la convergenza, senza per
questo portare a ottimi migliori {cite}`kennedy2002population`. La topologia
del vicinato è quindi un parametro di progetto, come per lo stormo il numero
di vicini che ogni storno tiene d'occhio.

`````

## Rimescolare invece di muoversi: gli algoritmi genetici

Formiche e particelle si spostano: esiste uno spazio, e ogni individuo vi
occupa una posizione che aggiorna. La terza famiglia di algoritmi rinuncia
anche a questo, e cambia il verbo: gli individui non si muovono, si
riproducono.

`````{tab} Elementare

Devi riempire uno zaino scegliendo fra venti oggetti, ciascuno con un suo peso
e un suo valore: il contenuto deve valere il più possibile, senza superare il
carico massimo. In questo problema non c'è
nessuna pendenza da seguire: una soluzione è un elenco di sì e di no, che dice
per ogni oggetto se entra nello zaino, e in un elenco così non esiste un «poco
più a destra» verso cui spostarsi.

Un algoritmo genetico parte da una popolazione di zaini riempiti a caso, quasi
tutti mediocri, e ripete tre operazioni prese dalla biologia.

La prima è la selezione: gli zaini che valgono di più hanno più probabilità di
avere figli. Il modo più semplice di selezionare è il torneo, in cui si
estraggono a caso due zaini e passa il migliore.

La seconda è l'incrocio: da due genitori nasce un figlio che prende la prima
parte dell'elenco da uno e il resto dall'altro. È l'operazione che manca alle
formiche e alle particelle, perché quelle si spostano, mentre gli zaini si
mescolano.

La terza è la mutazione: ogni tanto, a caso, una scelta si ribalta, e un
oggetto che c'era esce dallo zaino oppure uno che non c'era entra. La
mutazione impedisce alla popolazione di restare prigioniera del materiale
genetico di partenza, e svolge la stessa funzione dell'evaporazione nelle
formiche e dell'inerzia nelle particelle.

A queste operazioni si aggiunge una precauzione che dalla biologia non viene:
il migliore di ogni generazione passa alla successiva così com'è. Senza questa
precauzione la nuova generazione può essere peggiore della vecchia, perché
l'incrocio e la mutazione guastano anche ciò che funzionava.

Una popolazione, poi, permette di chiedere qualcosa in più di un solo
zaino migliore: l'intera serie dei compromessi, cioè lo zaino più prezioso per
ogni peso che sei disposto a portare.

L'incrocio contiene però una scommessa, da cui dipende il successo o il
fallimento di questi algoritmi: si assume che una buona soluzione sia fatta di
buoni pezzi, e che i pezzi di due soluzioni abbastanza buone, mescolati,
possano darne una migliore. Con lo zaino la scommessa vale, perché un buon
gruppo di oggetti resta buono anche accanto a un altro. Quando il valore
dipende da tutte le scelte insieme, e spezzare l'elenco toglie senso a tutte e
due le metà, l'incrocio produce soltanto rumore, e spreca tentativi.

`````

`````{tab} Superiore

John Holland fissa il quadro teorico nel 1975 {cite}`holland1975adaptation`.
Una soluzione candidata è codificata come una stringa, il *genotipo*, che nel
caso più semplice è binaria, e la funzione obiettivo prende il nome di
*fitness*. A ogni generazione si applicano tre operatori:

- **selezione**, che estrae i genitori con probabilità crescente con la
  fitness: in proporzione alla fitness (la selezione a «roulette») oppure per
  torneo, che è più robusta perché dipende solo dall’*ordine* dei valori e
  non dalla loro scala;
- **crossover**, che ricombina due genotipi (a un punto, a due punti o
  uniforme);
- **mutazione**, che perturba ogni gene con una piccola probabilità.

Quasi sempre si aggiunge l’**elitismo** (*elitism*), cioè il trasferimento
diretto dell'individuo migliore alla generazione successiva; senza di esso la
ricerca può peggiorare da una generazione all'altra.

La giustificazione classica dell'incrocio è l'ipotesi dei *building block*:
schemi parziali, corti e buoni, verrebbero propagati e combinati fra loro.
L'ipotesi poggia sul teorema degli schemi di Holland. Uno schema $H$ è
l'insieme dei genotipi che coincidono in alcune posizioni fissate (ad esempio
$1{*}{*}0{*}$).

Siano $m(H,t)$ il numero di individui della generazione $t$ che appartengono
allo schema, $f(H)$ la loro fitness media, $\bar{f}$ la fitness media della
popolazione, $\delta(H)$ la distanza fra la prima e l'ultima posizione fissata,
$o(H)$ il numero di posizioni fissate, $\ell$ la lunghezza del genotipo, e
infine $p_c$ e $p_m$ le probabilità di incrocio e di mutazione. Allora, con una
selezione proporzionale alla fitness (supposta positiva) e un crossover a un
punto, vale la disuguaglianza:

$$
\mathbb{E}\big[m(H, t+1)\big] \;\ge\; m(H, t)\,\frac{f(H)}{\bar{f}}
\left[1 - p_c\,\frac{\delta(H)}{\ell - 1} - o(H)\,p_m\right].
$$

In particolare, gli schemi corti, di ordine basso (cioè con poche posizioni
fissate) e con fitness sopra la media crescono di generazione in generazione.

La disuguaglianza riguarda però il valore atteso del singolo schema, e non
dice niente su come gli schemi si combinino fra loro. Per questo i *building
block* restano un'argomentazione euristica più che un teorema. Il loro limite
ha un nome preciso, **epistasi** (*epistasis*): quando il contributo di un gene
dipende fortemente dagli altri, spezzare il genotipo distrugge proprio
l'informazione che si voleva trasmettere, e il crossover si riduce a una
mutazione su larga scala. La codifica fa quindi parte del progetto
dell'algoritmo, perché stabilisce quali pezzi sono separabili.

Rispetto alle particelle la differenza operativa è che lo spazio delle
soluzioni non deve avere una metrica. PSO deve sommare posizioni e velocità, e
quindi richiede uno spazio vettoriale; un algoritmo genetico deve soltanto
saper ricombinare e perturbare le soluzioni, e per questo si applica anche a
permutazioni, alberi, grafi e programmi. Quando l'individuo è un programma si
parla di *programmazione genetica* (*genetic programming*).

Un secondo vantaggio, che la discesa del gradiente non offre e che l'algoritmo
genetico condivide con le altre metaeuristiche a popolazione, è
l'ottimizzazione **multi-obiettivo**. Poiché la popolazione è un insieme e non
un punto, la si può far convergere non su un singolo ottimo ma sull'intero
fronte di Pareto, cioè sull'insieme dei compromessi fra obiettivi in conflitto
(ad esempio accuratezza contro latenza, o prestazione contro consumo). È ciò
che fa NSGA-II {cite}`deb2002fast`, che ordina la popolazione per dominanza
invece che secondo un punteggio scalare. Con un metodo che segue un solo punto
bisognerebbe fissare in anticipo i pesi degli obiettivi, e rilanciare la
ricerca per ogni compromesso.

`````

Sullo zaino non ha nessun appiglio il metodo abituale, cioè la discesa del
gradiente con cui si addestrano le reti, presentata nel capitolo di
{doc}`matematica </Matematica/analisi-ottimizzazione>`: la discesa cerca il
punto più basso seguendo la direzione in cui la funzione decresce, e in un
elenco di sì e di no una direzione del genere non esiste.

Nel programma i venti oggetti, con i loro pesi e i loro valori, sono estratti a
caso una volta sola e poi restano fissi. Poiché sono soltanto venti, la
risposta esatta si può trovare provando tutte le combinazioni una per una, e
con quella si può giudicare il risultato dell'algoritmo.

```python
import numpy as np
from itertools import product

# --- l'istanza: 20 oggetti, uno zaino che regge 60 kg (fissata una volta) ---
istanza = np.random.default_rng(7)
N, CAPIENZA = 20, 60
peso   = istanza.integers(4, 20, N)
valore = istanza.integers(5, 40, N)

def bonta(pop):                      # quanto vale uno zaino; 0 se sfonda il limite
    return np.where(pop @ peso <= CAPIENZA, pop @ valore, 0)

def genetico(seme, POP=60, GEN=80, P_MUT=0.03):
    rng = np.random.default_rng(seme)
    pop = rng.integers(0, 2, size=(POP, N))          # una popolazione di zaini a caso
    for _ in range(GEN):
        f = bonta(pop)
        elite = pop[f.argmax()].copy()               # il migliore non si perde mai
        s = rng.integers(0, POP, size=(POP, 2))      # selezione: torneo a due
        genitori = np.where((f[s[:, 0]] >= f[s[:, 1]])[:, None], pop[s[:, 0]], pop[s[:, 1]])
        taglio = rng.integers(1, N, size=(POP, 1))   # incrocio a un punto:
        maschera = np.arange(N)[None, :] < taglio    # meta' da un genitore, meta' dall'altro
        figli = np.where(maschera, genitori, genitori[rng.permutation(POP)])
        figli ^= (rng.random((POP, N)) < P_MUT)      # mutazione: qualche bit ribaltato
        figli[0] = elite
        pop = figli
    return int(bonta(pop).max())

esiti = [genetico(s) for s in range(10)]
ottimo = max(sum(v for v, b in zip(valore, c) if b)
             for c in product([0, 1], repeat=N)
             if sum(p for p, b in zip(peso, c) if b) <= CAPIENZA)

# La stessa risposta con la programmazione dinamica: migliore[c] e' il valore
# piu' alto che si ottiene con capienza c usando gli oggetti visti finora.
migliore = [0] * (CAPIENZA + 1)
for p, v in zip(peso, valore):
    for c in range(CAPIENZA, p - 1, -1):
        migliore[c] = max(migliore[c], migliore[c - p] + v)

print("dieci esecuzioni:", esiti)
print("ottimo vero (forza bruta su 2^20 = 1 048 576 combinazioni):", ottimo)
print("ottimo con la programmazione dinamica:", migliore[CAPIENZA])
print(f"quante volte lo trova: {esiti.count(ottimo)}/10, con 4800 zaini provati su un milione")
```

```text
dieci esecuzioni: [228, 228, 228, 228, 224, 228, 228, 228, 228, 224]
ottimo vero (forza bruta su 2^20 = 1 048 576 combinazioni): 228
ottimo con la programmazione dinamica: 228
quante volte lo trova: 8/10, con 4800 zaini provati su un milione
```

Il risultato dice due cose, che vanno lette insieme. La prima è che
l'algoritmo prova quattromilaottocento zaini (sessanta per generazione, per
ottanta generazioni) su un milione e passa di combinazioni possibili, cioè meno
di mezzo per cento, e con questi soli tentativi arriva alla risposta esatta
otto volte su dieci. Le altre due volte si ferma a duecentoventiquattro contro
duecentoventotto, cioè meno del due per cento sotto l'ottimo. Per un problema
in cui non esiste alcuna pendenza da seguire, è un risultato notevole.

La seconda è che l'incertezza di quell’«otto volte su dieci» non si può
eliminare. [Un
algoritmo genetico non dà garanzie, e soprattutto non dice quanto gli è
mancato]{.pt-matita}. In questo caso lo sappiamo perché per lo zaino esiste
anche un algoritmo esatto e rapido, la programmazione dinamica, che con pesi
interi richiede un numero di operazioni dell'ordine di $n \cdot W$, dove $n$ è
il numero di oggetti e $W$ la capienza (qui $20 \cdot 60 = 1200$), e che arriva
anch'essa a 228.

Lo zaino serve qui da banco di prova con la risposta nota, ma un algoritmo
genetico si usa proprio dove una scorciatoia del genere non esiste, e lì
la risposta trovata ha lo stesso aspetto sia quando è giusta sia quando è
sbagliata.

Nel machine learning questa famiglia di algoritmi compare in due ambiti. Il
primo è la **ricerca di architetture** (*neural architecture search*), dove si
confondono spesso le due strade principali, il reinforcement learning e
l'evoluzione. La rete base di EfficientNet, ricordata fra le
{doc}`architetture storiche </DeepLearning/architetture-storiche>` del deep
learning, nasce da una ricerca automatica multi-obiettivo guidata dal
reinforcement learning, e non dall'evoluzione.

Sulla strada dell'evoluzione l'esempio tipico è AmoebaNet
{cite}`real2019regularized`, in cui a ogni passo si estrae a sorte un gruppo di
architetture e la migliore del gruppo (è la selezione a torneo) genera una
copia mutata; dalla popolazione si scarta poi la più vecchia, anche se è buona.
L'algoritmo non usa l'incrocio, e la scelta è coerente con l'ipotesi su cui
l'incrocio si fonda, cioè che una buona soluzione sia fatta di buoni pezzi
separabili: in un'architettura i pezzi non sono separabili, perché un blocco
che funziona bene in una rete può essere pessimo in un'altra.

Il secondo ambito comprende tutti i casi in cui l'obiettivo non è derivabile:
ad esempio la scelta di iperparametri discreti, la potatura di una rete, in
cui si decide *quali* pezzi togliere, o l'ottimizzazione di una pipeline di
preelaborazione.

## Perché non usare il gradiente

Formiche e particelle non usano mai la derivata della funzione da minimizzare,
cioè la sua pendenza: ne conoscono solo il valore, un punto alla volta. La
discesa del gradiente, presentata nella sezione su {doc}`analisi e
ottimizzazione </Matematica/analisi-ottimizzazione>`, scende invece seguendo
proprio quella pendenza. Il confronto fra le due famiglie va fatto con cura,
perché è il punto in cui questi metodi vengono spesso presentati senza il loro
costo.

`````{tab} Elementare

La differenza è quella che passa fra sentire la pendenza sotto i piedi e
doverla scoprire per tentativi. Chi sente la pendenza sa subito da che parte si
scende, e fa un passo nella direzione giusta. Chi non la sente deve fare un
passo a caso, misurare la quota nel punto in cui è arrivato e capire solo dopo
se la direzione era quella giusta.

Su una collina liscia il primo arriva in fondo in pochi passi, il secondo in
moltissimi, e fra i due non c'è confronto.

Ci sono però due situazioni in cui vince il secondo. La prima è un terreno
pieno di buche: chi segue la pendenza finisce nella buca più vicina e lì resta,
convinto di essere arrivato in fondo, mentre in un gruppo sparso per la valle è
probabile che qualcuno sia partito vicino alla buca giusta.

La seconda è quella in cui la pendenza non si può sentire affatto. Se il
«terreno» è, ad esempio, l'ordine in cui visitare venti città, o la scelta del
macchinario da assegnare a ciascuna lavorazione, non esiste nessuna direzione
in cui spostarsi di un millimetro, e l'unica strada è provare.

Quando le cose da decidere sono tante, però, quel «moltissimi» diventa
«impossibile». Chi sente la pendenza, infatti, la sente in tutte le direzioni
insieme: che siano due o un milione, gli basta appoggiare un piede per sapere,
per ciascuna, se si sale o si scende. Chi non la sente deve provarle una
alla volta, e [con un milione di direzioni gli servono almeno un milione di
passi soltanto per sapere da che parte andare]{.pt-matita}: la giornata finisce
prima.

Anche dove vince, infine, chi procede per tentativi non dà garanzie: quando si
ferma, non sa dire se si trova nel punto più basso della valle o soltanto nel
più basso che ha visto.

`````

`````{tab} Superiore

Formiche, sciami e algoritmi genetici sono metodi **senza derivate**
(*derivative-free*): interrogano la funzione obiettivo come una scatola nera, e
non ne richiedono né la differenziabilità né la continuità. Il loro campo
d'elezione sono i problemi in cui il gradiente non esiste, non si può calcolare
o non è informativo: funzioni non differenziabili, spazi combinatori (il
commesso viaggiatore non ha un gradiente, perché il suo dominio è un insieme di
permutazioni), valutazioni rumorose o prodotte da una simulazione, e paesaggi
fortemente multimodali, in cui il gradiente è informativo solo dentro il
bacino di attrazione da cui si parte.

Questi metodi consumano valutazioni della funzione obiettivo, e [in alta
dimensione il costo diventa proibitivo]{.pt-matita}, per una ragione precisa.
Con la retropropagazione una sola passata all'indietro produce tutte le $d$
derivate parziali di $\mathcal{L}$ rispetto ai parametri $\theta$, a un costo
dell'ordine di una passata in avanti: l'informazione ottenuta a ogni passo
cresce con $d$, mentre il costo no.

Un metodo senza derivate deve invece stimare una direzione utile a partire da
valori scalari. Con le differenze finite servono $d+1$ valutazioni per ogni
passo; per i metodi che esplorano direzioni casuali, Nesterov e Spokoiny
dimostrano che su funzioni convesse servono fino a $d$ volte le iterazioni del
metodo del gradiente {cite}`nesterov2017random`.

Per questo motivo nessuno addestra con uno sciame una rete da centinaia di
milioni di parametri; e per lo stesso motivo gli sciami restano in uso dove $d$
è piccolo e ogni valutazione è costosa (taratura di iperparametri,
progettazione ingegneristica, instradamento, schedulazione).

Per questi metodi, infine, non esiste una garanzia di convergenza all'ottimo
globale in tempo utile. Per alcune varianti dell'ottimizzazione a colonia di
formiche si dimostra che l'ottimo prima o poi viene trovato, ma senza alcun
limite sul tempo necessario {cite}`stutzle2002convergence`. Sono euristiche:
funzionano bene su molte istanze, ma nessuno può garantire che funzionino sulla
prossima, e presentarle come un'alternativa generale alla discesa del
gradiente non è giustificato.

`````

## Uno sciame in venti righe

Per vedere all'opera i vantaggi e i costi di questi metodi facciamo girare uno
sciame su una funzione di prova, la **funzione di Rastrigin**. La funzione
disegna una conca larghissima e regolare, che scende dolcemente verso il
centro; alla conca è sovrapposta un'ondulazione fitta e ordinata, che scava una
fossetta attorno a ogni coppia di numeri interi. In formula,
$f(\mathbf{x}) = 10\,d + \sum_{i=1}^{d}\big(x_i^2 - 10\cos 2\pi
x_i\big)$, sul quadrato che su ciascun asse va da $-5{,}12$ a $5{,}12$, qui con
$d = 2$.

Il minimo globale, cioè il fondo vero, sta nell'origine e vale zero. Le
fossette sono $11^2 = 121$, e dal fondo di ciascuna tutte le direzioni salgono:
è un paesaggio costruito apposta per mettere in difficoltà chi segue la
pendenza.

```python
import numpy as np


# Rastrigin in due dimensioni: minimo globale in (0, 0), dove vale 0.
# Tutt'attorno un reticolo di conche locali, attorno a ogni coppia di interi.
def rastrigin(X):
    return 10 * X.shape[1] + np.sum(X**2 - 10 * np.cos(2 * np.pi * X), axis=1)


rng = np.random.default_rng(7)     # seme fisso: il risultato e' riproducibile
n, d = 30, 2                       # trenta particelle in due dimensioni
w, c1, c2 = 0.73, 1.50, 1.50       # inerzia, spinta personale, spinta sociale

X = rng.uniform(-5.12, 5.12, (n, d))       # posizioni iniziali, sparse a caso
V = rng.uniform(-1.0, 1.0, (n, d))         # velocita' iniziali
P, fP = X.copy(), rastrigin(X)             # miglior punto di ogni particella
g = int(np.argmin(fP))                     # indice del migliore del gruppo

for t in range(1, 61):
    r1, r2 = rng.random((n, d)), rng.random((n, d))
    V = w * V + c1 * r1 * (P - X) + c2 * r2 * (P[g] - X)
    X = np.clip(X + V, -5.12, 5.12)        # nessuno esce dal dominio
    f = rastrigin(X)
    meglio = f < fP                        # chi ha battuto il proprio record
    P[meglio], fP[meglio] = X[meglio], f[meglio]
    g = int(np.argmin(fP))
    if t % 10 == 0:
        print(f"iterazione {t:3d}   f = {fP[g]:.6f}   "
              f"x = ({P[g][0]:+.4f}, {P[g][1]:+.4f})")
```

```text
iterazione  10   f = 1.948778   x = (-0.9332, +0.0325)
iterazione  20   f = 0.000262   x = (+0.0008, -0.0008)
iterazione  30   f = 0.000262   x = (+0.0008, -0.0008)
iterazione  40   f = 0.000262   x = (+0.0008, -0.0008)
iterazione  50   f = 0.000213   x = (+0.0010, -0.0004)
iterazione  60   f = 0.000168   x = (+0.0009, +0.0000)
```

Alla decima iterazione il punto migliore che lo sciame conosce si trova nella
fossetta accanto a quella centrale, scavata attorno al punto di coordinate
meno uno e zero, il cui fondo vale uno invece di zero. Nel punto trovato la
funzione vale poco meno di due, perché lo sciame non è ancora arrivato nemmeno
in fondo a quella fossetta.

Un metodo che segue la pendenza, partendo da lì, scivolerebbe in fondo a quella
fossetta e ci resterebbe per sempre, perché dal fondo tutte le direzioni
salgono. [Lo sciame ne esce entro la ventesima iterazione, e ne esce senza
alcuna informazione sulla pendenza]{.pt-matita}: una particella che si trovava
altrove, richiamata verso il punto migliore conosciuto, si è fermata prima di
raggiungerlo, nella fossetta centrale, e lì ha trovato un valore più basso.
Dalla ventesima iterazione in poi il gruppo si limita a rifinire un valore già
piccolissimo.

Il costo si conta in valutazioni della funzione. A ogni iterazione lo sciame
valuta la funzione nei trenta punti in cui si trovano le sue particelle; le
iterazioni sono sessanta, più la valutazione iniziale, quindi le valutazioni
sono in tutto milleottocentotrenta. In due dimensioni sono pochissime. In mille
dimensioni le valutazioni sarebbero ancora milleottocentotrenta, e non
basterebbero: solo per capire in quale direzione si scende ne servirebbero
almeno mille a ogni passo, cioè più di metà delle valutazioni disponibili per
un passo solo.

Il successo, però, non è garantito. Il programma dello sciame parte da
posizioni estratte a caso, e con numeri casuali diversi l'esito cambia.
Ripetendo l'esecuzione trecento volte e cambiando ogni volta soltanto il seme,
lo sciame arriva al fondo vero in duecentosettantasette casi su trecento: poco
più di nove volte su dieci, non sempre.

### Il confronto a parità di spesa

Il confronto con la discesa del gradiente si fa spesso senza tenere conto
della spesa. Fatta partire da un solo punto preso a caso, la discesa arriva al
fondo vero due volte su trecento; nelle altre duecentonovantotto si ferma
nella fossetta da cui è partita. Duecentosettantasette contro
due sembra un confronto schiacciante, ma è scorretto, perché mette trenta
esploratori contro uno solo, e milleottocentotrenta valutazioni contro
sessanta passi.

Rifacciamo il confronto a parità di esploratori e di spesa, come chiede la
regola prudente della {doc}`sezione sul costo del coordinamento
<costo-del-coordinamento>`. Alla discesa si danno gli stessi trenta punti
iniziali dello sciame: da ciascuno si compiono sessanta passi, e si tiene il
migliore dei trenta risultati. In tutto sono milleottocento calcoli del
gradiente, poco meno delle milleottocentotrenta valutazioni dello sciame.

L'ampiezza del passo è $0{,}0025$, cioè metà del limite oltre il quale la
discesa diverge: in fondo a una fossetta la curvatura vale
$2 + 40\pi^2 \approx 397$, e il limite è $2$ diviso la curvatura, poco più di
cinque millesimi. Con questa ampiezza bastano poche decine di passi per
arrivare in fondo alla fossetta da cui si parte.

In queste condizioni la discesa arriva al fondo vero sessantasette volte su
trecento, cioè poco più di una volta su cinque, contro le nove su dieci dello
sciame. Lo sciame vince ancora, e nettamente, ma di circa quattro volte, e non
delle quasi centoquaranta del confronto precedente.

Il confronto è perfino generoso verso la discesa, perché le fornisce il
gradiente esatto. Quando la funzione è una scatola nera il gradiente va
stimato per tentativi, e in due dimensioni occorrono tre valutazioni per
passo: con la stessa spesa dello sciame, la discesa può fare venti passi da
ciascun punto, e il risultato resta sessantasette su trecento. Finché la
discesa arriva in fondo alla fossetta da cui è partita, il numero e la
lunghezza dei passi non cambiano il numero di prove riuscite, ma soltanto la
spesa.

Più interessante del numero stesso è capire da dove viene. Le partenze singole
sono in tutto novemila, cioè trecento prove da trenta punti ciascuna, e ne
riescono settantadue: otto su mille, un valore che si spiega con l'estensione
della fossetta centrale. La fossetta è larga circa uno per uno, dentro un
quadrato di lato dieci e un quarto, e occupa quindi poco meno dell'uno per
cento dell'area: partire lì dentro è un evento casuale che si verifica una
volta ogni cento e poco più.

Ogni punto iniziale, insomma, è come un biglietto di una lotteria che vince otto
volte su mille, e ogni prova ne gioca trenta.

Le vincite dei trenta biglietti, però, non si possono sommare: trenta per otto
farebbe ventiquattro su cento, ma una prova in cui vincono due biglietti resta
una prova riuscita, e va contata una volta sola.

La domanda giusta è quella opposta: in quante prove perdono tutti e trenta i
biglietti? Un biglietto perde novecentonovantadue volte su mille, e la
probabilità che perdano tutti e trenta si ottiene moltiplicando quel numero per
sé stesso trenta volte: il risultato è poco meno di ottanta su cento. Le prove
che vanno a segno sono il resto, poco più di una su cinque, cioè sessantaquattro
su trecento.

In formula: se $p = 0{,}008$ è la probabilità che una partenza riesca, una
prova da trenta partenze riesce con probabilità
$1 - (1-p)^{30} \approx 0{,}214$. Se ne attendono sessantaquattro
riuscite, e il programma ne conta sessantasette.

Resta da escludere, sui dati, che lo stesso numero venga per caso da un
meccanismo diverso. Contiamo le prove in cui almeno un punto di partenza
cadeva dentro la fossetta centrale: sono sessantasei, e riescono tutte e
sessantasei. Le prove riuscite sono in tutto sessantasette, quindi una sola è
riuscita partendo interamente da fuori. In questo esperimento, dunque, partire
nel posto giusto è sempre bastato, ed è quasi sempre stato necessario.

In definitiva, [la discesa con trenta ripartenze non ha imparato niente in più
di quella a partenza singola]{.pt-matita}: ha soltanto avuto trenta biglietti
invece di uno.

Tutti questi numeri sono prodotti da un unico programma, che ripete le
trecento prove con gli stessi numeri casuali e con una soglia dichiarata:
«arrivare al fondo vero» vuol dire scendere sotto un centesimo.

```python
# Le trecento prove del confronto: semi 0..299. Ogni prova usa gli STESSI
# trenta punti iniziali per lo sciame e per le trenta ripartenze della
# discesa; la rastrigin e' quella definita sopra.
def sciame(X0, rng, anello=False):
    n, d = X0.shape
    w, c1, c2 = 0.73, 1.50, 1.50
    X = X0.copy()
    V = rng.uniform(-1.0, 1.0, (n, d))
    P, fP = X.copy(), rastrigin(X)
    for t in range(1, 61):
        if anello:   # sente soltanto i due vicini di posto, e se stesso
            terne = np.stack([np.roll(fP, 1), fP, np.roll(fP, -1)])
            guida = P[(np.arange(n) + np.argmin(terne, axis=0) - 1) % n]
        else:        # tutti sentono il migliore dell'intero gruppo
            guida = P[int(np.argmin(fP))]
        r1, r2 = rng.random((n, d)), rng.random((n, d))
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (guida - X)
        X = np.clip(X + V, -5.12, 5.12)
        f = rastrigin(X)
        meglio = f < fP
        P[meglio], fP[meglio] = X[meglio], f[meglio]
    return fP.min()


def discese(X0, passo=0.0025, passi=60):
    X = X0.copy()
    for _ in range(passi):
        G = 2 * X + 20 * np.pi * np.sin(2 * np.pi * X)   # gradiente esatto
        X = np.clip(X - passo * G, -5.12, 5.12)
    return rastrigin(X)


s_ok = a_ok = d1_ok = d30_ok = d20_ok = singole_ok = conca = conca_ok = 0
for seme in range(300):
    rng = np.random.default_rng(seme)
    X0 = rng.uniform(-5.12, 5.12, (30, 2))
    stato = rng.bit_generator.state   # l'anello avra' gli stessi sorteggi
    s_ok += sciame(X0, rng) < 1e-2            # la soglia del «fondo vero»
    rng.bit_generator.state = stato
    a_ok += sciame(X0, rng, anello=True) < 1e-2
    f_disc = discese(X0)                      # 30 partenze x 60 passi
    d1_ok += f_disc[0] < 1e-2                 # partenza singola: il primo punto
    d30_ok += f_disc.min() < 1e-2             # il migliore delle trenta
    d20_ok += discese(X0, passi=20).min() < 1e-2
    singole_ok += int((f_disc < 1e-2).sum())  # tutte le 9000 partenze singole
    in_conca = np.all(np.abs(X0) < 0.5, axis=1).any()
    conca += in_conca
    conca_ok += in_conca and (f_disc.min() < 1e-2)

p = singole_ok / 9000
print(f"sciame, migliore del gruppo:    {s_ok} su 300")
print(f"sciame, vicini sull'anello:     {a_ok} su 300")
print(f"discesa, partenza singola:      {d1_ok} su 300")
print(f"discesa, trenta ripartenze:     {d30_ok} su 300")
print(f"  con venti passi invece di 60: {d20_ok} su 300")
print(f"partenze singole riuscite:      {singole_ok} su 9000")
print(f"prove nate in conca centrale:   {conca} (riuscite: {conca_ok})")
print(f"atteso dal conto dei biglietti: {round((1 - (1 - p) ** 30) * 300)} su 300")
```

```text
sciame, migliore del gruppo:    277 su 300
sciame, vicini sull'anello:     191 su 300
discesa, partenza singola:      2 su 300
discesa, trenta ripartenze:     67 su 300
  con venti passi invece di 60: 67 su 300
partenze singole riuscite:      72 su 9000
prove nate in conca centrale:   66 (riuscite: 66)
atteso dal conto dei biglietti: 64 su 300
```

Il programma confronta anche due modi di diffondere, dentro lo sciame,
l'informazione sul punto migliore. Nel modo usato finora ogni particella
conosce il migliore dell'intero gruppo, comunicato a tutte; nell'altro le
trenta particelle sono disposte in cerchio, e ciascuna riceve l'informazione
soltanto dalle due che le stanno accanto. Con gli stessi numeri casuali e le
stesse sessanta iterazioni, lo sciame ad anello arriva al fondo vero 191 volte
su 300, invece di 277. L'informazione, infatti, viaggia di vicino in vicino:
impiega una quindicina di iterazioni per fare mezzo giro del cerchio, e il
viaggio ricomincia ogni volta che qualcuno trova un punto migliore. Lo sciame
ad anello converge quindi più lentamente, e in sessanta iterazioni arriva in
fondo meno spesso.

Nei due casi gli individui sono identici, e cambia soltanto chi ascolta chi;
eppure cambia anche il risultato del gruppo. È la tesi degli storni, ritrovata
dentro un algoritmo. Più lento, però, non vuol dire peggiore in assoluto,
perché collegamenti più fitti fanno convergere prima senza per questo trovare
ottimi migliori {cite}`kennedy2002population`; a parità di iterazioni,
l'esperimento misura la velocità.

I tre parametri del programma dello sciame pesano le tre spinte: proseguire
nella direzione in cui la particella si stava muovendo, tornare verso la sua
posizione migliore, andare verso la posizione migliore del gruppo.

I valori usati non sono quelli del 1995 ma quelli oggi standard, e non sono
stati trovati per tentativi: vengono da un'analisi di Clerc e Kennedy del 2002,
che introduce il **fattore di costrizione** (*constriction factor*) e
stabilisce per quali valori la velocità delle particelle non cresce senza
limite. L'analisi fornisce due numeri, uno per l'inerzia e uno per le altre due
spinte, che sono uguali fra loro: arrotondati, sono lo `0.73` e i due `1.50`
del programma. Con spinte troppo forti lo sciame si disperde e non si ricompone
più; con questi valori resta unito, e nessuno deve regolare a mano l'ampiezza
dei passi.

## Venticinque agenti in un paese

Negli sciami molte unità quasi banali risolvono insieme un problema. Con i
modelli di linguaggio diventa possibile riunire molte unità tutt'altro che
banali e impiegarle in un compito che non è un problema di ottimizzazione:
comportarsi come persone.

Il lavoro di riferimento è quello di Park e colleghi del 2023
{cite}`park2023generative`, già presentato nella {doc}`sezione sulle
architetture degli agenti </Agenti/architetture-e-valutazione>` a proposito
della memoria che dura: venticinque agenti in un paese simulato, ciascuno con
un archivio di ricordi scritti in linguaggio naturale.

Il risultato più citato è un comportamento emergente, innescato da una sola
riga: gli sperimentatori danno a un agente l'intenzione di organizzare una
festa di San Valentino, e da quel momento nessuno guida più la diffusione
della notizia. L'invito si propaga di bocca in bocca, e alla fine tredici
agenti su venticinque ne sanno qualcosa e cinque si presentano alla festa.

L'architettura comprende un flusso di osservazioni, il recupero, la
riflessione e la pianificazione, e qui ne servono due parti. La prima è la
**riflessione** (*reflection*): il momento in cui l'agente si ferma, rilegge
ciò che gli è appena successo e ne ricava una conclusione più generale, che
aggiunge ai propri ricordi. La seconda, la più imitata senza essere capita, è
la **funzione di recupero a tre termini**, che risponde alla domanda di
qualunque memoria grande: fra diecimila ricordi, quali sono i pochi da mettere
nel contesto in questo momento?

`````{tab} Elementare

I tre termini sono i tre voti del bibliotecario che, nella
{doc}`sezione sulle architetture
degli agenti </Agenti/architetture-e-valutazione>`, sceglieva dal diario le
pagine giuste: quanto è recente il ricordo, quanto è importante e quanto
c'entra con quello che l'agente sta facendo. Nessuno dei tre basta da solo. Chi
guarda solo l'orologio ricorda l'ultima cosa successa; chi guarda solo
l'importanza torna sempre allo stesso trauma; chi guarda solo la pertinenza
ripesca frasi che somigliano alla domanda ma risalgono a sei mesi prima.

Prima di sommare i tre voti bisogna saperli misurare. La **freschezza**
si misura così: ogni ora che passa il ricordo perde mezzo centesimo della
freschezza che gli era rimasta, e poiché la perdita è sempre una
frazione di ciò che resta, la freschezza cala in fretta all'inizio e poi
sempre più lentamente. L'orologio, però, non parte dal momento in cui il
ricordo è nato, ma dall'ultima volta in cui è stato ripescato: così un fatto
di sei mesi fa a cui hai ripensato ieri è ancora fresco. Partendo da uno, dopo
cinquanta ore la freschezza vale 0,78 e dopo duecento 0,37.

Sommare i tre criteri è un'operazione delicata, perché sono misurati su scale
diverse. L'importanza è un voto da 1 a 10 che l'agente assegna da sé; gli altri
due sono numeri compresi fra zero e uno. Facciamo il conto su tre ricordi in
gara:

| ricordo | freschezza | importanza | pertinenza | somma diretta |
|---|---|---|---|---|
| A: di un'ora fa, molto attinente | 0,995 | 3 | 0,82 | 4,82 |
| B: di duecento ore fa, drammatico | 0,367 | 8 | 0,44 | 8,81 |
| C: di cinquanta ore fa, così così | 0,778 | 5 | 0,60 | 6,38 |

Con la somma diretta vince B, poi viene C, poi A: è l'ordine dell'importanza,
e gli altri due criteri non hanno contato niente, perché un voto da 1 a 10
sovrasta due numeri compresi fra 0 e 1.

Il rimedio è [mettere le tre colonne sulla stessa scala prima di
sommarle]{.pt-matita}. In ogni colonna il migliore dei tre ricordi prende 1, il
peggiore prende 0, e quello di mezzo prende la frazione che gli spetta in base
alla sua posizione fra i due. Sulla freschezza, ad esempio, il migliore è A
con 0,995 e il peggiore è B con 0,367: C, che sta a 0,778, ha percorso due
terzi scarsi della distanza fra i due, e prende quindi 0,65.

| ricordo | freschezza | importanza | pertinenza | **somma** |
|---|---|---|---|---|
| A | 1 | 0 | 1 | **2,00** |
| B | 0 | 1 | 0 | **1,00** |
| C | 0,65 | 0,40 | 0,42 | **1,47** |

La classifica si è rovesciata: adesso vince A, il ricordo recente e pertinente,
e il ricordo drammatico ma vecchio finisce ultimo. È la differenza fra un
agente che ragiona sul presente e un agente ossessionato dal proprio passato
più intenso.

I voti riportati sulla stessa scala, però, dipendono dai concorrenti: un
ricordo prende 1 perché è il migliore dei tre in gara, non perché valga 1 in
assoluto, e lo stesso ricordo, in un'altra terna, ne uscirebbe con un
punteggio diverso.

`````

`````{tab} Superiore

Il punteggio di recupero di un ricordo è una somma pesata di tre segnali,

$$
s(e, q) \;=\; \alpha_{\text{rec}}\,\widetilde{\text{rec}}(e)
\;+\; \alpha_{\text{imp}}\,\widetilde{\text{imp}}(e)
\;+\; \alpha_{\text{rel}}\,\widetilde{\text{rel}}(e, q),
$$

dove $e$ è un ricordo, $q$ la situazione corrente, e la tilde indica che ogni
termine è stato riscalato con una normalizzazione min-max nell'intervallo
$[0,1]$ prima della somma. Nel lavoro originale i tre pesi valgono tutti $1$,
[e così la normalizzazione è l'unico meccanismo che impedisce al termine con
l'escursione più ampia di dominare]{.pt-matita}. Sommando direttamente un voto
in $[1,10]$ e due grandezze in $[0,1]$, il voto basta da solo a fissare
l'ordine di due ricordi ogni volta che le loro importanze distano più di due
punti, perché le altre due grandezze, insieme, non possono colmare quella
differenza.

Poiché il riscalamento è relativo all'insieme dei candidati, il punteggio non
è assoluto: lo stesso ricordo ottiene valori diversi a seconda degli altri
ricordi con cui è confrontato.

La **recenza** (*recency*) decade esponenzialmente con il tempo simulato
trascorso dall'ultimo recupero di quel ricordo, con un fattore $0{,}995$ per
ora. L'emivita è $\ln 0{,}5 / \ln 0{,}995 \approx 138$ ore, poco meno
di sei giorni simulati, e il tempo caratteristico è all'incirca
$1/0{,}005 = 200$ ore (il valore esatto, $-1/\ln 0{,}995$, è $199{,}5$).

Si tratta della stessa forma dell'evaporazione del feromone, con un $\rho$
molto più piccolo: la colonia dimentica in due
cicli perché deve continuare a esplorare, mentre un agente dimentica in
duecento ore perché deve restare la stessa persona.

La **pertinenza** (*relevance*) è la similarità del coseno fra l'embedding del
ricordo e quello della query, cioè il recupero denso già incontrato nel RAG.
L’**importanza** (*importance*) è l'unico segnale anomalo, perché non si
calcola ma si chiede al modello: questo assegna al ricordo un voto di salienza
da 1 a 10 nel momento in cui lo scrive, con tutti i pregiudizi che ha su che
cosa conti in una vita.

Ai tre segnali si sovrappone un quarto meccanismo, la riflessione, che non
scatta a orario fisso ma quando la somma delle importanze degli eventi recenti
supera una soglia (150 nell'implementazione degli autori, che nei loro
esperimenti produce due o tre riflessioni al giorno). Di conseguenza una
giornata senza eventi rilevanti non produce riflessioni, e una giornata densa
ne produce diverse.

Quando la riflessione scatta, l'agente si pone le domande più salienti sul
proprio periodo recente, risponde con proposizioni astratte e le inserisce nel
flusso come ricordi nuovi, ciascuno con la sua importanza e la sua recenza.

Il meccanismo è una retroazione: le sintesi competono con le osservazioni
grezze nel recupero successivo, e sopra le prime riflessioni se ne formano
altre. Ne risulta un albero di astrazioni costruito dal basso, e in questo
punto l'architettura è delicata, perché un'inferenza sbagliata in un livello
basso diventa una premessa per tutti i livelli superiori.

Le tre misure dei comportamenti sociali emergenti che il lavoro propone fanno
di Smallville,
il paese simulato, un esperimento multi-agente, e non venticinque esperimenti
su un agente. La prima è la **diffusione dell'informazione**: quanti agenti
conoscono un fatto inizialmente noto a uno solo (ad esempio, la festa passa da
$1$ a $13$ agenti su $25$ in due giorni simulati, una candidatura da $1$ a
$8$). La seconda è la **formazione di relazioni**, misurata sul grafo non
orientato in cui un arco unisce due agenti che si conoscono a vicenda, con
densità $\operatorname{dens}(G) = 2|E| / \bigl(|V|(|V|-1)\bigr)$, che sale da
$0{,}167$ a $0{,}74$. La terza è il **coordinamento**: dei dodici invitati
alla festa se ne presentano cinque.

Le prime due misure si ottengono intervistando gli agenti, e per questo gli
autori verificano ogni risposta affermativa nell'archivio di ricordi
dell'agente: sulla festa e sulla candidatura nessuna risposta era inventata,
sulle conoscenze reciproche lo erano sei su 453 (l’1,3%).

`````

## Che cosa dimostra una simulazione di persone

Le trascrizioni di questi esperimenti sono convincenti: gli agenti si
invitano, ricordano di essersi conosciuti, si giustificano se arrivano in
ritardo. La tentazione di usare simulazioni del genere come prova del
comportamento umano è forte, ma senza dati reali alle spalle questo passaggio
non è lecito.

Tutto dipende da una parola che gli autori usano con cura, e che chi li cita
spesso trascura: gli agenti producono comportamenti **credibili**
(*believable*), che non vuol dire fedeli. La valutazione di Park e colleghi
misura proprio la credibilità, giudicata da persone che leggono le risposte
degli agenti. Mostra che l'architettura completa supera le versioni a cui manca
la memoria, la riflessione o la pianificazione, e perfino le risposte scritte
da persone reclutate per immedesimarsi negli agenti; non misura quanto quei
comportamenti somiglino a quelli di una popolazione reale.

Una parte della credibilità, poi, viene dal modello di linguaggio stesso. Un
modello addestrato su enormi quantità di testo umano è, per costruzione, un
sistema che produce continuazioni verosimili di testo umano. Di conseguenza,
quando gli si chiede di comportarsi come una persona, il fatto che il risultato
somigli a una persona è in buona parte ciò che il modello è costruito per fare,
e non una scoperta.

C'è anche un aspetto più insidioso: la nostra sensazione di aver visto qualcosa
di vero cresce con la qualità del modello, cioè con la sua abilità nel
produrre testo convincente, e questa abilità, di per sé, non dice nulla sulla
verità.

Gli stessi autori lo precisano in una nota a piè di pagina: i loro agenti, come
i personaggi animati della Disney, mirano a dare un senso di credibilità, ma
non implicano una vera capacità di agire in autonomia.

[Credibile non vuol dire predittivo]{.pt-matita}: perché una simulazione dica
qualcosa sulle società reali, dovrebbe riprodurre non i singoli comportamenti
verosimili, ma le loro distribuzioni: quante persone su venticinque verrebbero
davvero alla festa, e in quali condizioni non ne verrebbe nessuna.

Su questo non c'è alcuna garanzia, e ci sono anzi indizi contrari. Un modello
di linguaggio riflette le proporzioni del proprio corpus di addestramento, non
quelle della popolazione che si vorrebbe studiare, e le opinioni che
esprime si discostano in modo sostanziale da quelle di molti gruppi della
popolazione, anche quando gli si chiede di parlare a nome di uno di quei
gruppi {cite}`santurkar2023whose`.

Il fatto che tredici agenti su venticinque abbiano saputo della festa riguarda
la simulazione, e non è una stima di come si diffonde un invito in un paese.

Ne discende una regola d'uso precisa. Come **generatori di ipotesi** queste
simulazioni sono legittime e utili: fanno emergere dinamiche a cui non si era
pensato, permettono di provare a costo quasi nullo interfacce e scenari prima
di coinvolgere delle persone, e sono un banco di prova per le architetture di
agenti, che è il loro contributo principale. Come **prova** del comportamento
di una popolazione non bastano, e nessuna quantità di trascrizioni convincenti
le avvicina a una prova, perché ciò che le rende convincenti non è ciò che le
renderebbe affidabili.

Un agente simulato ha un valore predittivo, che si può misurare, in un caso
diverso: quando è costruito a partire dai dati di persone reali e confrontato
con risposte che non ha visto.

Ad esempio, lo stesso gruppo di ricerca ha costruito agenti a partire da
interviste di due ore a 1.052 persone. Nella versione più recente del lavoro
(2026), sulle domande di una grande indagine sociale statunitense, gli agenti
riproducono le risposte delle persone con un'accuratezza pari all’83-86% della
coerenza che le persone stesse mostrano quando ripetono l'indagine due
settimane dopo; gli agenti costruiti sui soli dati demografici si fermano al
74% {cite}`park2026grounded`. Anche in questo caso, però, il valore predittivo
riguarda quelle persone e quel tipo di domande, non una popolazione
qualunque.

Chi presenta come un risultato sulle persone l'esito di una simulazione che
non poggia su dati reali scambia per un dato l'uscita del proprio modello.

## La regola di interazione come variabile di progetto

Dagli storni alle formiche, passando per agenti che si scrivono, votano,
dibattono e imparano, è cambiato quasi tutto: la complessità dei partecipanti,
il loro costo, perfino il fatto che si parlino o no. Non è cambiata la
variabile di progetto, che resta sempre la regola di interazione. I sei o sette
vicini che lo storno tiene d'occhio, i collegamenti che il progettista concede
o nega, il tipo di messaggio scritto in cima al biglietto, il premio dato alla
squadra o al singolo, la velocità con cui il feromone svanisce, il vicinato che
una particella ascolta: sono tutti la stessa variabile, regolata su sistemi
diversi.

In tutti questi sistemi vale lo stesso principio: [a parità di individui, la
regola di interazione determina il comportamento del gruppo]{.pt-matita}. Vale
per gli storni sopra Termini, che restano uniti contando i vicini e che, nelle
simulazioni, si spezzerebbero molto più spesso se li scegliessero in base alla
distanza in metri {cite}`ballerini2008interaction`. Vale per una colonia di
formiche artificiali, che con la stessa formula e un parametro di evaporazione
diverso esplora per sempre oppure si fossilizza sul primo tentativo.

Vale infine per una squadra di agenti da costruire. Accanto alla domanda su
quale modello mettere dentro ciascun agente, che è importante, ce n'è una che
si dimentica: che cosa può scrivere ciascuno, a chi, quando, e chi decide
dopo.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Prima dei modelli di linguaggio, il multi-agente era soprattutto
  ottimizzazione: tante unità quasi banali, nessuno che comanda, e una
  soluzione che emerge dall'interazione. Il capostipite è l’ottimizzazione a
  colonia di formiche {cite}`dorigo1996ant`, nata al Politecnico di Milano fra
  il 1991 e il 1992 (un articolo di convegno e la tesi di dottorato di Marco
  Dorigo). Fra due strade che portano allo stesso cibo, quella corta viene
  percorsa più spesso e accumula più traccia: è il tempo a misurare le strade,
  senza che nessuna formica le confronti. Ogni formica, poi, lascia tanta più
  traccia quanto più è stato buono il giro appena finito: così la traccia
  registra il merito e non il traffico.
- L’evaporazione è ciò che permette di esplorare. Se ogni sera metà della
  traccia evapora, una strada che continua a essere usata non se ne accorge,
  mentre una strada abbandonata sparisce in una settimana; la velocità
  dell'evaporazione stabilisce per quanti giorni il gruppo ricorda. Senza
  evaporazione la prima strada trovata per caso resta per sempre la più
  marcata, e la colonia si fossilizza.
- La memoria del gruppo non sta negli individui ma nell’ambiente: è la
  stigmergia, cioè la lavagna condivisa della sezione sulle topologie. Una
  squadra di agenti che si coordina lasciando file in una cartella comune fa lo
  stesso, e incontra gli stessi problemi: che cosa succede se uno scrive mentre
  scrive un altro, chi ha messo lì una certa cosa, e che cosa fa dimenticare
  allo spazio comune ciò che non serve più.
- Nello sciame di particelle {cite}`kennedy1995particle`, nato togliendo pezzi
  a una simulazione di stormo {cite}`reynolds1987flocks`, ciascuna cerca il
  punto più basso di una valle nella nebbia spostandosi un po’ verso il proprio
  ricordo, un po’ verso il punto migliore trovato dal gruppo e un po’ nella
  direzione in cui stava già andando. È quest'ultima spinta a farle superare il
  punto migliore conosciuto e guardare appena più in là: senza di essa, il
  metodo smette di trovare i punti più bassi.
- Gli algoritmi genetici {cite}`holland1975adaptation` cambiano verbo: gli
  individui non si spostano, si riproducono (selezione, incrocio, mutazione, e
  il migliore che passa sempre alla generazione successiva). L'incrocio è una
  scommessa dichiarata, cioè che una buona soluzione sia fatta di buoni pezzi
  separabili, e la scommessa cade quando ogni scelta dipende troppo da tutte le
  altre: il modo in cui si scrive la soluzione fa parte del progetto
  dell'algoritmo. In compenso questi algoritmi non hanno bisogno di una
  pendenza da seguire: basta saper mescolare due soluzioni e cambiarne un pezzo
  a caso. Per questo vanno bene anche quando la soluzione è un elenco di sì e
  di no, come gli oggetti da mettere nello zaino, o un ordine, come la sequenza
  in cui visitare venti città. E poiché in gara non c'è un solo candidato ma
  un'intera popolazione, sparsa, è più probabile che qualcuno sia partito
  vicino alla risposta giusta. Sullo zaino a venti oggetti l'algoritmo trova la
  risposta esatta otto volte su dieci, provando meno di mezzo per cento delle
  combinazioni, e non dice mai quanto gli è mancato.
- Questi metodi non sentono la pendenza: provano un punto e ne misurano la
  quota. Servono dove la pendenza non c'è, non si può calcolare o non dà
  informazioni utili (terreni pieni di buche, misure rumorose, scelte in cui
  non ci si può spostare di un millimetro, come l'ordine in cui visitare venti
  città), e il loro costo si conta in tentativi: sulla valle piena di fossette
  dell'esempio lo sciame trova il fondo vero in 277 prove su 300. Il confronto,
  però, va fatto a parità di esploratori e di spesa, altrimenti è falsato: una
  discesa del gradiente lanciata da un punto solo arriva al fondo due volte su
  trecento, ma lanciata dagli stessi trenta punti dello sciame, con la stessa
  spesa, ci arriva poco più di una volta su cinque. Lo sciame vince di circa
  quattro volte, non di quasi centoquaranta. Se poi ogni particella sente
  soltanto i due vicini invece del migliore di tutti, in sessanta iterazioni lo
  sciame arriva al fondo 191 volte su 300: anche qui conta chi ascolta chi.
  Quando le variabili sono tantissime, infine, il rapporto si rovescia, e
  questi metodi non sono un'alternativa generale.
- Nelle società simulate {cite}`park2023generative` la parte da capire è come
  si scelgono i ricordi da rimettere davanti all'agente: quanto è recente il
  ricordo, quanto è importante, quanto c'entra con quello che l'agente sta
  facendo. I tre criteri vanno messi sulla stessa scala prima di sommarli,
  altrimenti decide quasi da solo quello con i numeri più grandi. Le
  riflessioni scattano quando si accumulano cose importanti, non a orari fissi,
  e tornano nella memoria. Quegli agenti, però, producono comportamenti
  credibili (*believable*), e questo è in buona parte ciò che un modello di
  linguaggio sa fare per costruzione, non una scoperta sul comportamento umano.
  Le simulazioni valgono come generatori di ipotesi, ma come prova sulle
  persone non bastano: sono convincenti proprio perché il modello è addestrato
  a produrre testo umano verosimile. Un valore predittivo lo hanno soltanto
  agenti costruiti sui dati di persone reali e controllati su risposte che non
  hanno visto.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Prima dei modelli di linguaggio il multi-agente era soprattutto
  ottimizzazione: molte unità quasi banali, nessun controllore centrale, e una
  soluzione che emerge dall'interazione. Il capostipite è l’ottimizzazione a
  colonia di formiche {cite}`dorigo1996ant`, nata al Politecnico di Milano fra
  il 1991 e il 1992 (un articolo di convegno e la tesi di dottorato di Marco
  Dorigo). Una formica sceglie l'arco con probabilità
  $p_{ij} \propto \tau_{ij}^{\alpha}\eta_{ij}^{\beta}$, che bilancia feromone
  e visibilità, e a fine giro deposita $Q/L_k$, una quantità tanto maggiore
  quanto più è buono il giro che ha costruito: la traccia registra il merito,
  non il traffico.
- L’evaporazione è ciò che permette di esplorare. Con
  $\tau_{ij} \leftarrow (1-\rho)\tau_{ij} + \Delta\tau_{ij}$ la traccia è una
  somma a pesi esponenzialmente decrescenti, con un orizzonte di $1/\rho$
  cicli; senza evaporazione la retroazione positiva fossilizza la colonia sul
  primo cammino trovato per caso (comportamento di stagnazione).
- La memoria del gruppo non sta negli individui ma nell’ambiente: è la
  stigmergia, cioè la lavagna condivisa della sezione sulle topologie. Una
  squadra di agenti che si coordina lasciando file in una cartella condivisa fa
  lo stesso, e ha gli stessi problemi: la contesa fra scritture simultanee, la
  provenienza di ciò che è scritto, e il meccanismo che fa dimenticare allo
  spazio comune ciò che non serve più.
- Nell'ottimizzazione a sciame di particelle {cite}`kennedy1995particle`, nata
  togliendo pezzi a una simulazione di stormo alla Reynolds
  {cite}`reynolds1987flocks`, ogni particella combina l'inerzia, l'attrazione
  verso la propria posizione migliore e quella verso la posizione migliore del
  gruppo. Il sorpasso è voluto: senza inerzia il metodo diventa inefficace
  nella ricerca degli ottimi globali.
- Gli algoritmi genetici {cite}`holland1975adaptation` cambiano verbo: gli
  individui non si spostano, si ricombinano (selezione, crossover, mutazione,
  più l'elitismo). Il crossover si fonda su una scommessa esplicita, che una
  buona soluzione sia fatta di buoni blocchi separabili, e la scommessa cade
  quando i geni interagiscono troppo (*epistasi*): la codifica fa parte del
  progetto dell'algoritmo. In compenso non serve una metrica sullo spazio, e
  quindi il metodo si applica a permutazioni, alberi e programmi; la
  popolazione permette di convergere su un intero fronte di Pareto
  invece che su un punto solo {cite}`deb2002fast`. Sullo zaino a venti oggetti
  l'algoritmo trova l'ottimo esatto otto volte su dieci, provando meno di mezzo
  per cento delle combinazioni, e non dice mai quanto gli è mancato.
- Questi metodi non usano il gradiente, e quindi servono dove il gradiente
  non esiste, non si calcola o non è informativo (funzioni non
  differenziabili, valutazioni rumorose, spazi combinatori); il loro costo si
  misura in valutazioni della funzione obiettivo. Sulla funzione di Rastrigin
  in due dimensioni lo sciame trova il minimo globale in 277 prove su 300, con
  1830 valutazioni. Il termine di paragone va preso a parità di budget, come
  impone la regola prudente della sezione sul costo del coordinamento: la
  discesa del gradiente a partenza singola riesce in 2 prove su 300, ma con
  trenta ripartenze, cioè con gli stessi trenta punti iniziali dello sciame e
  la stessa spesa (60 passi di ampiezza $0{,}0025$, 1800 gradienti; oppure 20
  passi con il gradiente stimato per differenze, 1800 valutazioni), riesce in
  67 prove. Fra queste, 66 sono i semi che avevano un punto iniziale nella
  conca giusta, e riescono tutti; uno solo riesce partendo da fuori. Con il
  vicinato ad anello invece del migliore globale lo sciame scende a 191 su 300
  nello stesso numero di iterazioni. In alta dimensione il rapporto si
  rovescia: per i metodi senza derivate il costo cresce con $d$
  {cite}`nesterov2017random`, e questi metodi non sono un'alternativa generale.
- Nelle società simulate {cite}`park2023generative` la parte da capire è il
  recupero a tre termini (recenza, importanza, pertinenza), normalizzati e
  sommati con pesi uguali: senza normalizzazione il termine con l'escursione
  più ampia decide l'ordine ogni volta che le differenze superano l'escursione
  degli altri due. Le riflessioni scattano per accumulo di importanza, non a
  orari fissi, e rientrano nella memoria. Gli agenti, però, producono
  comportamenti credibili (*believable*), una qualità che la loro valutazione
  misura e che viene in buona parte dal modello di linguaggio: non è una
  scoperta sul comportamento umano. Queste simulazioni sono legittime come
  generatori di ipotesi e insufficienti come prova sul comportamento di una
  popolazione. Il valore predittivo si misura solo su agenti costruiti a
  partire dai dati di persone reali e convalidati su risposte non viste (83-86%
  della coerenza test-retest delle persone stesse {cite}`park2026grounded`), e
  le opinioni dei modelli restano disallineate da quelle di molti gruppi
  demografici {cite}`santurkar2023whose`.
```

`````

La regola di interazione resta la variabile da progettare in ogni sistema in
cui agisce più di una parte. Il capitolo
{doc}`Audio oltre la voce </Audio/overview>` lascia i modelli linguistici e
riparte da un segnale grezzo, l'onda che esce da un microfono; gli strumenti,
però, restano, e il Transformer riappare presto, con simboli che descrivono un
suono al posto delle parole.
