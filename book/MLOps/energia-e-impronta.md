---
titolo_ricerca: "Consumo energetico dei modelli: dal FLOP al grammo"
descrizione: "Quanta energia consuma un modello: come si passa dai FLOP ai joule
  e ai grammi di CO2, il peso dell'addestramento contro l'uso e che cosa si può
  fare."
---
# Il conto in energia

Di un modello si dichiara quasi tutto: il numero dei parametri, l'accuratezza,
i millisecondi che impiega a rispondere e i **FLOP** di una passata, cioè le
singole operazioni aritmetiche (moltiplicazioni e somme) che il modello
esegue. Quasi mai si dichiara quanta elettricità consuma.

Quanta energia richieda il calcolo è una domanda vecchia quanto i chip. Per i
modelli di linguaggio l'hanno posta nel 2019 Strubell, Ganesh e McCallum, che
hanno provato a quantificare l'energia di un addestramento
{cite}`strubell2019energy`. Alcune delle loro stime sono state poi corrette.
Quella per la ricerca automatica dell'architettura dell'Evolved Transformer,
in particolare, supponeva che ogni architettura candidata fosse addestrata sul
compito completo, mentre la ricerca reale ne usava una versione ridotta.
Ricalcolate sul compito ridotto, sull'hardware e sul centro dati effettivi, le
emissioni sono risultate 88 volte più basse: un fattore 18,7 viene dal compito,
e un fattore di circa 5 dalla macchina e dal centro dati
{cite}`patterson2021carbon`.

Le cifre di questo campo invecchiano in fretta, perché dipendono dall'hardware
dell'anno in cui sono state calcolate, dal centro dati e perfino dall'ora del
giorno. La catena di passaggi che porta da un'operazione aritmetica a un grammo
di anidride carbonica, al contrario, non invecchia, e ciascun anello della
catena è un punto su cui si può intervenire.

## Dal FLOP al joule

L'energia si misura in **joule** (J). Il kilowattora che compare in bolletta
vale 3,6 milioni di joule, mentre un'operazione aritmetica su un chip ne
richiede qualche milionesimo di milionesimo, cioè qualche picojoule (pJ). Il
primo anello della catena va dalle operazioni aritmetiche ai joule, e si fonda
sulla stessa fisica della {doc}`memoria di una GPU </GPU/gerarchia-memoria>`,
considerata qui dal lato dell'energia anziché da quello del tempo.

`````{tab} Elementare

Verrebbe da pensare che l'energia di un computer se ne vada nei calcoli, e che
più moltiplicazioni si fanno, più corrente si consumi. Spesso, invece, la
corrente serve soprattutto ad altro.

Una tabella dell'ingegnere Mark Horowitz, di Stanford, riporta l'energia
richiesta da ciascuna operazione, e per capire che cosa succede ne bastano due
righe.
Una moltiplicazione, insieme alla somma che la segue, dentro il processore usa
poco meno di cinque picojoule. Per prendere un numero dalla memoria che sta
fuori dal chip ne servono circa 640, più di cento volte tanto. Il
picojoule è un'unità troppo piccola per farsene un'idea, e ciò che conta è il
rapporto fra i due valori.

La differenza ha una ragione fisica: per portare un numero dall'esterno fino al
chip bisogna far cambiare stato a lunghissime piste di rame, e ogni cambiamento
di stato assorbe corrente. Un numero che si trova già dentro il chip attraversa
pochissimo rame, e prenderlo consuma più o meno quanto il calcolo che poi si
esegue su quel numero.

Questi due valori, da soli, non dicono ancora dove vada a finire la maggior
parte dell'energia. Come nella gerarchia di memoria di una GPU, il chip è un
tavolo di lavoro e la memoria esterna è l'armadio in fondo alla stanza. Chi
attraversa la stanza per prendere un numero e ci fa un calcolo solo passa la
giornata a fare avanti e indietro; chi con lo stesso numero fa trecento calcoli
quasi non si accorge del tragitto.

Dividendo 640 per poco meno di cinque si trova la soglia che separa i due casi:
circa centoquaranta calcoli per ogni numero preso da fuori (il valore preciso
dipende dal chip e da quante cifre ha ogni numero). [Sotto la soglia la
corrente se ne va soprattutto nei viaggi verso la memoria; sopra, nei
calcoli]{.pt-matita}.

Quando un modello genera il testo una parola alla volta si trova molto sotto la
soglia, perché per produrre una sola parola il computer rilegge tutti i pesi
del modello. Se il modello serve molte persone insieme, quella lettura si
divide fra tutte; gli appunti di ogni conversazione, però, vanno comunque
riletti uno per uno.

Nella generazione parola per parola, quindi, ridurre i viaggi conta più di ogni
altra cosa, ed è a questo che servono le tecniche del capitolo sulle GPU:
tenere i dati vicino al processore ed eseguire più operazioni in un solo
passaggio, invece di andare e tornare. Là i viaggi facevano perdere tempo, qui
fanno consumare corrente, e i due effetti vanno insieme: chi toglie viaggi va
più veloce e consuma meno. L'addestramento e la lettura di un prompt lungo
stanno sopra la soglia, e lì ridurre i viaggi cambia poco.

`````

`````{tab} Superiore

I valori di riferimento vengono da una tabella di Horowitz del 2014, che
riporta l'energia per operazione in un nodo tecnologico a 45 nm
{cite}`horowitz2014computing`. Una moltiplicazione-accumulo in `float32`
comprende una moltiplicazione ($3{,}7$ pJ) e un'addizione ($0{,}9$ pJ), per un
totale di $4{,}6$ pJ. Una lettura a 32 bit dalla DRAM arriva a circa 640 pJ
nella versione della tabella che circola di più, cioè oltre due ordini di
grandezza sopra la moltiplicazione-accumulo. Un accesso a una piccola memoria
interna al chip, da 8 a 32 KB, è dello stesso ordine dell'aritmetica, fra $5$ e
$10$ pJ; una da un megabyte ne richiede già una cinquantina, e il resto del
salto è dovuto all'uscita dal chip.

I valori assoluti dipendono dal nodo tecnologico e dal progetto del chip,
mentre il loro rapporto è la parte robusta della tabella, e con il tempo è
peggiorato, perché la densità dei transistor è migliorata più in fretta di
quanto sia diminuita l'energia necessaria a trasportare un bit.

Il rapporto fra due costi unitari non basta ancora a stabilire dove finisca
l'energia di un carico di lavoro. Serve anche l’**intensità aritmetica** del
modello roofline, cioè il numero di operazioni eseguite per ogni byte letto: è
la stessa grandezza con cui {doc}`Misurare un servizio
</MLOps/metriche-di-servizio>` ha distinto il prefill dal decode. L'energia
spesa per leggere i dati e quella spesa per le operazioni si equivalgono a
un'intensità di circa settanta FLOP/byte, la soglia sotto la quale prevale il
movimento dei dati. Infatti 640 picojoule ogni quattro byte corrispondono a
160 pJ per byte, mentre una moltiplicazione-accumulo da $4{,}6$ pJ conta come
due operazioni, cioè $2{,}3$ pJ per FLOP, e $160/2{,}3 \approx 70$. Per ogni
numero a 32 bit letto, la soglia corrisponde a 280 FLOP (140
moltiplicazioni-accumulo).

La tabella, però, circola in più versioni, e quella più citata, da cui vengono
i valori usati fin qui, non è della relazione originale ma di una ripresa nella
letteratura sulle reti compresse. I singoli valori differiscono: la
moltiplicazione in virgola mobile a 32 bit è data ora a $3{,}7$ ora a $4$
picojoule; la lettura dalla DRAM vale $640$ picojoule nella ripresa, riferita a
32 bit, e fra $1{,}3$ e $2{,}6$ nanojoule nella tabella originale, riferita a
64 bit. Riportati allo stesso byte, i valori delle due versioni quasi
coincidono all'estremo inferiore: $160$ picojoule per byte nella ripresa, fra
$162$ e $325$ nella relazione. Il salto di oltre due ordini di grandezza fra
aritmetica e DRAM compare in entrambe le versioni, mentre la soglia si
sposta. Con la moltiplicazione a 4 pJ scende a sessantacinque FLOP per byte
invece che a settanta; con i nanojoule della relazione, divisi per gli otto
byte della lettura, cade fra settanta e centoquaranta, cioè può arrivare al
doppio.

Più di ogni altra differenza, a spostare la soglia è il formato dei dati. Nella
stessa tabella la moltiplicazione e l'addizione a 16 bit valgono $1{,}1$ e
$0{,}4$ pJ, quindi una moltiplicazione-accumulo a 16 bit richiede $1{,}5$ pJ,
cioè $0{,}75$ pJ per FLOP. Con la DRAM della ripresa la soglia sale allora a
$160/0{,}75 \approx 210$ FLOP/byte. Anche con un'interfaccia della DRAM
migliorata, la cui energia secondo la relazione può scendere, nel caso
migliore, a 10 pJ per bit (80 per byte), la soglia resta attorno a cento. Il
giudizio qualitativo non cambia, perché la generazione di una sequenza sola ha
un'intensità di circa uno e la lettura di un prompt di qualche migliaio di
FLOP/byte; a cambiare è il valore della soglia, e conviene sapere da quale
tabella e da quale formato proviene quello che si usa.

Sotto la soglia, qualunque sia il suo valore esatto, [l'energia se ne va quasi
tutta nel movimento dei dati]{.pt-matita}. È il caso della generazione token
per token, in cui, per una sequenza sola, l'intensità è dell'ordine dell'unità
e l'aritmetica assorbe circa l'uno per cento dell'energia (con molte sequenze
insieme la quota sale, a un quinto circa con 64 sequenze da duemila token, e
con contesti di migliaia di token resta minoritaria). Sopra la soglia prevale
invece l'aritmetica: la lettura di un prompt lungo e una passata di
addestramento stanno dall'altra parte del ginocchio. Ridurre il movimento dei
dati, quindi, conta molto dove il carico è limitato dalla memoria
(*memory-bound*), cioè in quasi tutta l'inferenza interattiva, e poco altrove.

Dal lato dell'energia, questo giustifica le tecniche del {doc}`capitolo sulle
GPU </GPU/overview>`: il riuso dei dati in shared memory, la fusione dei
kernel, la precisione ridotta (che dimezza i byte da trasferire prima ancora di
alleggerire i calcoli) e l'array sistolico, che esiste per far passare un dato,
letto una sola volta, attraverso decine di unità di calcolo.

La stessa scomposizione permette di stimare l'energia di un token generato.
Consideriamo un passo di decode con $b$ sequenze, ciascuna con un contesto di
$n_{\text{ctx}}$ token: l'energia per token è

$$
e_{\text{tok}} \approx \Big(\frac{M_w}{b} + n_{\text{ctx}}\, m_{\text{kv}}\Big)\,
e_{\text{byte}} + 2N_p\, e_{\text{FLOP}},
$$

dove $N_p$ è il numero di parametri, $M_w$ il numero di byte dei pesi,
$m_{\text{kv}}$ il numero di byte di KV cache per token, e $e_{\text{byte}}$,
$e_{\text{FLOP}}$ sono rispettivamente l'energia per byte letto dalla DRAM e
per operazione. Il termine dei pesi si divide per il batch, dato che i pesi
letti a ogni passo servono a tutte le sequenze; quello della cache no, perché
ogni sequenza ha la propria. È la stessa struttura dell'intensità $I(b)$ di
{doc}`Quante repliche accendere </MLOps/capacita-e-costo>`.

Prendiamo ad esempio $e_{\text{byte}} = 80$ pJ (la DRAM con interfaccia
migliorata), $e_{\text{FLOP}} = 0{,}75$ pJ (aritmetica a 16 bit) e un modello
da $N_p = 7\cdot10^9$ parametri ($M_w = 14$ GB). Con $b = 1$ la lettura dei
pesi richiede circa 1,1 J per token, cento volte la decina di millijoule
dell'aritmetica. Con $b = 64$ la lettura dei pesi scende a circa 17,5 mJ per
token, e a quel punto diventa rilevante la cache: con contesti di duemila token
e 128 KiB per token, aggiunge circa 21 mJ a ogni token di ogni sequenza, più
della quota dei pesi. Questi valori si riferiscono a un nodo tecnologico ormai
vecchio: servono a stimare le proporzioni fra i termini, non il consumo
effettivo.

Per l'energia di un intero carico di lavoro esistono due stime, approssimate ma
utili: una a consuntivo e una a preventivo. A consuntivo, l'energia è il
prodotto della potenza media dell'acceleratore per il tempo di esecuzione.
L'approssimazione è grossolana, perché la potenza dipende da *che cosa* si
calcola, ma le due grandezze si misurano con strumenti già disponibili:
`nvidia-smi` espone la potenza istantanea della GPU, i contatori RAPL l'energia
consumata dalla CPU.

A preventivo si parte dai FLOP. Un addestramento esegue circa $6N_pD$ FLOP,
dove $N_p$ è il numero di parametri e $D$ il numero di token (la
{doc}`sezione sui grandi modelli linguistici </Transformers/llm>` scrive la
stessa legge con $N$). L'energia è allora
$E \approx 6N_pD / (\text{MFU}\cdot \phi)$, dove $\phi$ è il numero di FLOP per
joule di picco della scheda (i FLOP al secondo di picco divisi per la sua
potenza di targa) e MFU è la frazione del picco effettivamente raggiunta.

Con $N_p = 7\cdot10^9$, $D = 10^{12}$, una scheda da circa $10^{15}$ FLOP/s a
700 W e un MFU del $40\%$, si ottengono $4{,}2\cdot10^{22}$ FLOP e circa
$7\cdot10^{10}$ J, cioè una ventina di MWh per le sole schede. Con un PUE di
$1{,}1$ (il rapporto fra il consumo dell'intero centro dati e quello delle
macchine) e una rete a $400$ g/kWh, le emissioni sono circa nove tonnellate di
CO₂e (anidride carbonica equivalente, che conta insieme tutti i gas serra). Il
calcolo attribuisce alla scheda la potenza di targa per tutto il tempo, che è
un valore massimo e non una media, e trascura CPU, rete e memoria dei nodi: il
primo errore porta a sovrastimare, il secondo a sottostimare. La stima indica
comunque dove intervenire, perché l'energia dipende dall'MFU quanto
dall'efficienza della scheda.

`````

## Dal joule al grammo

Il secondo anello della catena esce dal chip e riguarda l'edificio che ospita
le macchine e la rete elettrica che lo alimenta.

`````{tab} Elementare

Non tutta la corrente che entra in un centro dati arriva alle macchine: una
parte la assorbono il condizionamento, gli alimentatori e le batterie che
tengono acceso l'impianto quando la corrente salta. Questo consumo aggiuntivo
si misura con il **PUE**, il rapporto fra il consumo dell'intero edificio e la
corrente arrivata alle macchine. In una struttura moderna il PUE sta fra 1,1 e
1,3; in una vecchia supera 2, e per ogni watt di calcolo se ne consuma un
altro, in gran parte per raffreddare le macchine.

Il PUE, però, è una media calcolata su tutto l'edificio e su tutto l'anno. Se
spegni il tuo addestramento per una notte, il consumo dell'edificio cala
dell'energia che assorbivano le tue macchine e di poco altro, perché le luci,
le batterie e la ventilazione restano accese comunque. Chi attribuisce al suo
lavoro anche il venti per cento di consumo aggiuntivo, quindi, ne sovrastima
l'energia. Il rapporto basta per conoscere l'ordine di grandezza e per
confrontare due lavori nello stesso centro dati, dove pesa allo stesso modo su
tutti e due, ma non per il consumo esatto di un singolo lavoro.

La stessa elettricità, poi, non inquina allo stesso modo dappertutto. Un
kilowattora prodotto dove la rete è idroelettrica o nucleare porta con sé
qualche decina di grammi di anidride carbonica; dove si brucia carbone ne porta
più di ottocento. Il valore cambia anche da un'ora all'altra, perché di notte,
o quando manca il vento, la rete accende centrali diverse.

Oltre alla media del luogo e al valore dell'ora c'è poi un altro modo di
contare. Chi acquista a contratto energia eolica o solare per il suo centro
dati la sottrae dal totale anche nelle ore in cui dalla presa esce la corrente
della rete comune, e con questo metodo la stessa corrente risulta molto più
pulita. [Prima di confrontare due cifre bisogna sapere quale metodo è stato
usato]{.pt-matita}.

I tre fattori (la corrente delle macchine, il PUE dell'edificio e quanto
inquina la rete) si moltiplicano fra loro, non si sommano. Per questo dimezzare
il consumo delle macchine e spostare il lavoro su una rete che inquina la metà
hanno lo stesso effetto sul totale.

Le decisioni da cui dipendono questi fattori, però, non hanno tutte lo stesso
peso. Un gruppo di ricerca di Google guidato da David Patterson ha misurato
l'effetto di quattro scelte nell'addestramento di un modello grande. Il lavoro
le elenca senza stabilire una classifica, ma ordinate secondo l'effetto formano
una scala.

In cima c'è il modello: uno denso attiva tutti i suoi parametri a ogni parola,
mentre una miscela di esperti (*mixture of experts*) ne attiva solo una piccola
parte, e a parità di qualità il modello denso può consumare più di dieci volte
tanto. Segue il luogo in cui si esegue il lavoro, cioè la rete elettrica, che
fa variare le emissioni da cinque a dieci volte anche restando nello stesso
paese. Viene poi la macchina: una costruita per il machine learning rende da
due a cinque volte più di una generica, a parità di corrente. Per ultimo c'è
l'edificio, cioè il PUE, con un effetto da 1,4 a 2 volte.

Queste misure risalgono al 2021, riguardano l'addestramento e sono destinate a
invecchiare. Quando il modello risponde alle richieste sono in gioco le stesse
grandezze, cioè quanta parte del modello si attiva e con quale corrente, ma per
questa fase il lavoro non ne ha misurato l'ampiezza.

`````

`````{tab} Superiore

L'intera catena si scrive in una sola formula:

$$
\text{gCO}_2\text{e} \;=\; E_{\text{IT}} \;\times\; \text{PUE} \;\times\; I_{\text{rete}},
$$

dove $E_{\text{IT}}$ è l'energia consumata dalle apparecchiature informatiche
(in kWh), il **PUE** (*Power Usage Effectiveness*) è il rapporto fra l'energia
totale della struttura e quella delle apparecchiature, e $I_{\text{rete}}$ è
l’**intensità di carbonio** (*carbon intensity*) della rete elettrica, in
grammi di CO₂ equivalente per kWh.

Su ciascun fattore agisce una figura diversa: su $E_{\text{IT}}$ chi progetta
il modello e ne scrive il codice; sul PUE chi progetta il centro dati (nelle
strutture efficienti sta fra $1{,}1$ e $1{,}3$, in quelle mal progettate supera
$2$, e la differenza è dovuta in gran parte al raffreddamento); su
$I_{\text{rete}}$ chi sceglie dove e quando eseguire il lavoro. Quest'ultimo
fattore varia di oltre un ordine di grandezza fra reti diverse e di alcune
volte fra ore diverse della stessa rete.

Il PUE, però, è un rapporto calcolato sull'intero edificio e sull'intero anno.
Moltiplicarlo per l’$E_{\text{IT}}$ di *un* singolo carico di lavoro
presuppone che i consumi ausiliari crescano in proporzione al carico, mentre
una quota rilevante di questi consumi (illuminazione, gruppi di continuità a
vuoto, ventilazione di base) è fissa. Per questo il PUE
**marginale** di un lavoro aggiuntivo è di norma più basso di quello medio, e
la formula sovrastima. In direzione opposta, il PUE non comprende né le
perdite di trasmissione della rete elettrica né il consumo d'acqua. Va quindi
bene per l'ordine di grandezza e per confrontare due lavori nello stesso centro
dati, dove il fattore si semplifica, ma non per il valore assoluto di un
singolo lavoro.

[Anche il valore di $I_{\text{rete}}$ va scelto, perché per lo stesso carico se
ne possono adottare quattro diversi]{.pt-matita}. C'è la media annuale della
rete in cui si trova il centro dati (il metodo *location-based*); c'è
l'intensità oraria; c'è quella marginale, cioè l'intensità della centrale che
si accende per coprire il carico aggiuntivo; e c'è il valore contrattuale, che
detrae l'energia rinnovabile acquistata dall'azienda (il metodo
*market-based*). Per spostare un lavoro nel tempo conta l'intensità oraria; per
decidere se un lavoro in più fa accendere una centrale conta quella marginale.

La differenza fra i metodi è grande. Per il 2024 Google dichiara per i suoi
centri dati 345 g/kWh con il primo metodo e 94 con l'ultimo (345 meno 251 di
energia pulita acquistata). Per il prompt di testo mediano dell'assistente
Gemini, nel maggio 2025, stima inoltre 0,24 Wh, 0,26 millilitri d'acqua e, con
l'ultimo metodo, 0,03 g di CO₂e (comprese le emissioni di fabbricazione
dell'hardware) {cite}`elsworth2025measuring`. È una misura legata alla sua
data, e va letta insieme al metodo di conteggio con cui è stata ottenuta.

Patterson e colleghi {cite}`patterson2021carbon` misurano quattro leve e le
elencano senza stabilire un ordine; qui le ordiniamo per ampiezza. Sui modelli
che avevano a disposizione nel 2021 la leva più grande è la scelta del modello:
una rete grande ma ad attivazione sparsa, in cui a ogni passo si attiva solo una
piccola parte dei parametri (a differenza di una rete *densa*), può consumare
meno di un decimo dell'energia di una rete densa, a parità di qualità. Segue la
collocazione geografica, cioè la rete elettrica su cui gira il lavoro, che fa
variare le emissioni di un fattore da cinque a dieci anche all'interno dello
stesso paese e della stessa organizzazione. Le altre due leve sono più piccole:
l’hardware specializzato per il machine learning rende da due a cinque volte
più di un sistema generico, e un centro dati progettato bene è da 1,4 a 2 volte
più efficiente di uno tipico (il PUE).

Quelle quattro leve sono misurate su architetture del 2021 e hanno una
scadenza. Se ne ricava comunque una gerarchia: le due leve più grandi sono
scelte di progetto (quale modello usare, e dove eseguirlo), e vengono prima
dell'hardware e dell'edificio. La prima spetta a chi costruisce il modello,
mentre la scelta del luogo spesso non dipende dal team che costruisce il
modello, perché spetta a chi gestisce l'infrastruttura.

`````

## Addestrare una volta, servire un miliardo di volte

Per confrontare l'energia dell'addestramento con quella delle risposte bisogna
considerare l'intera vita del modello. Il confronto, però, è falsato da un
errore di prospettiva: l'addestramento si vede, la somma delle risposte no.

L'energia dell'addestramento si spende una volta sola: è grande, visibile,
misurabile, e si può documentare con la sua data in un articolo scientifico.
L'energia di una risposta è invece minima, ma va moltiplicata per un numero
enorme di risposte: se il modello risponde a milioni di richieste al giorno per
due anni, il totale supera facilmente l'energia spesa per addestrare il
modello.

C'è un momento, nella vita di un modello, in cui l'energia di tutte le
risposte date fin lì eguaglia quella spesa per costruirlo. È il **punto di
pareggio**, che si raggiunge dopo $R^\ast = E_{\text{add}}/e_{\text{inf}}$
richieste, dove $E_{\text{add}}$ è l'energia dell'addestramento ed
$e_{\text{inf}}$ quella media di una risposta. Con $r$ richieste al giorno lo
si raggiunge in $R^\ast/r$ giorni.

Le misure dirette dell'energia per richiesta, fatte compito per compito,
mostrano che $e_{\text{inf}}$ è molto più alta per i modelli generativi che per
un classificatore dedicato. Nei dati del 2023 i valori mediani sono intorno
a 0,04 kWh ogni mille richieste per generare testo, contro 0,002 per
classificarlo, e intorno a 1,4 contro 0,007 per generare e per classificare
immagini {cite}`luccioni2024power`.

Consideriamo un esempio con numeri di fantasia. Se l'addestramento ha
richiesto l'energia di dieci milioni di risposte e il modello ne dà un milione
al giorno, il pareggio arriva al decimo giorno, e dopo due anni l'addestramento
pesa poco più dell'uno per cento del totale. Il pareggio non ha un valore
universale: dipende dalle dimensioni del modello e da quante richieste riceve,
e va calcolato caso per caso; dalla durata del servizio dipende invece se lo si
raggiunge.

Esiste però un dato misurato, e va nella stessa direzione. Nei centri dati di
Google, in una settimana d'aprile del 2019, del 2020 e del 2021, circa tre
quinti dell'energia spesa per il machine learning (ricerca, sviluppo e
produzione compresi) servivano a rispondere alle richieste e due quinti ad
addestrare {cite}`patterson2022plateau`. Ne discende un ordine di priorità, da
tenere presente quando si sceglie fra un modello grande e uno piccolo rifinito
bene.

[Per un modello che resta a lungo in servizio, le leve principali sono dunque
quelle che riducono l'energia delle risposte]{.pt-matita}, e coincidono con
quelle che fanno risparmiare denaro e tempo. Si alleggerisce il modello,
scrivendone i pesi con meno cifre o togliendo quelli meno utili (la
quantizzazione e la potatura di {doc}`LLMOps </MLOps/llmops>`); si servono
molte richieste in una volta sola; e non si ricalcola ciò che è già stato
calcolato (il riuso del prefisso di {doc}`Misurare un servizio
</MLOps/metriche-di-servizio>`).

A queste se ne aggiunge una più drastica, che non alleggerisce il modello ma
lo sostituisce: la **distillazione**. Consiste nell'addestrare un modello
piccolo a imitare le risposte di uno grande, per poi mettere in servizio
soltanto il piccolo, ed è descritta in {doc}`Un modello piccolo che imita
</Efficienza/un-modello-piccolo-che-imita>`, nel capitolo sull'efficienza.
L'addestramento del modello piccolo si aggiunge a quello del grande, quindi la
distillazione conviene solo se il servizio dura abbastanza perché l'energia
risparmiata a ogni richiesta compensi quella spesa per addestrarlo. È un
pareggio dello stesso tipo, calcolato sulla differenza fra le energie per
richiesta dei due modelli.

## Il carbonio che c'è già dentro

Resta un contributo che non compare nella bolletta elettrica: il **carbonio
incorporato** (*embodied carbon*) nell'hardware, cioè le emissioni dovute
soprattutto alla sua fabbricazione, quasi tutte prodotte prima che il
dispositivo venga acceso.

`````{tab} Elementare

Prima ancora di essere acceso, un chip ha già richiesto energia:
quella necessaria a estrarre e purificare il silicio, a far funzionare una
fabbrica che è fra gli impianti industriali più energivori che esistano, a
trasportare il prodotto finito. Le emissioni che ne derivano sono il carbonio
incorporato, la parte dell'impronta che un dispositivo si porta dietro fin
dalla nascita.

Quanto questa parte pesi sul totale dipende da quattro cose: per quale frazione
della sua vita il chip lavora, quanta corrente assorbe mentre lavora, quanti
anni dura quella vita e quanto inquina quella corrente. Una scheda da centro
dati (un *acceleratore*, cioè un chip progettato per eseguire in fretta i
calcoli del machine learning) resta in funzione ventiquattr'ore al giorno per
cinque anni. Poiché consuma tanto e così a lungo, la quota dovuta alla sua
fabbricazione diventa una parte minore del totale, e tanto più piccola quanto
più inquina la corrente che usa.

Un oggetto che si accende di rado si trova all'estremo opposto. Un sensore che
si attiva due volte al giorno lavora per una frazione minuscola del tempo in
cui esiste, e quindi consuma pochissimo: la parte più grande della sua impronta
è stata fissata in fabbrica, prima che qualcuno lo accendesse, e non c'è modo
di recuperarla.

I due casi portano a scelte opposte. Nel centro dati conviene sostituire la
scheda vecchia appena ne esce una che esegue gli stessi calcoli con meno
corrente, a una condizione: che le emissioni della corrente risparmiata, fino
alla fine della vita della scheda vecchia, superino quelle prodotte per
fabbricare la nuova. Dove la rete brucia carbone questo succede in fretta; dove
la rete è pulita può volerci più della vita che restava alla scheda vecchia, e
allora conviene tenerla.

Con il sensore vale il contrario. Sostituirlo significa fabbricare da capo un
dispositivo per risparmiare briciole di corrente, e [la scelta ambientale che
conta diventa tenerlo in servizio più a lungo]{.pt-matita}, perché un programma
che continua a girare sul dispositivo vecchio evita che se ne debba costruire
uno nuovo.

`````

`````{tab} Superiore

Distinguiamo fra carbonio **operativo**, quello della catena
$E_{\text{IT}} \times \text{PUE} \times I_{\text{rete}}$, e carbonio
incorporato, cioè le emissioni di fabbricazione, trasporto e smaltimento, che
si ammortizzano sulla vita utile del dispositivo. In funzione del tempo il
totale è

$$
C_{\text{totale}} = C_{\text{operativo}}(t) + C_{\text{incorporato}} \cdot
\frac{t}{T_{\text{vita}}},
$$

dove $t$ è il tempo trascorso in servizio e $T_{\text{vita}}$ la vita utile
attesa del dispositivo, cioè l'intervallo su cui si ripartisce il carbonio di
fabbricazione. A utilizzo costante anche il termine operativo cresce in
proporzione al tempo, e nel rapporto fra i due termini $t$ si semplifica: il
rapporto dipende invece dal **fattore di utilizzo** (la frazione del tempo in
cui il dispositivo lavora), dalla potenza che il dispositivo assorbe quando
lavora, dalla durata della vita utile e dall'intensità $I_{\text{rete}}$ che
entra nel carbonio operativo. In un acceleratore da centro dati, con utilizzo
alto e una vita di qualche anno, prevale il carbonio operativo; in un
dispositivo *edge*, con un utilizzo dell'ordine dell'uno per cento, prevale
quello incorporato.

L'addestramento di BLOOM (176 miliardi di parametri, su una rete a circa 57
g/kWh) dà un ordine di grandezza per il primo caso. Luccioni e colleghi stimano
24,7 tonnellate di CO₂e dovute al consumo dinamico, 14,6 dovute al consumo
delle macchine a vuoto e 11,2 di carbonio incorporato di server e schede, cioè
il 22% di un totale di 50,5 {cite}`luccioni2023estimating`. Su una rete così
pulita prevale ancora l'operativo, ma l'incorporato supera un quinto del
totale. Per il secondo caso, nei dispositivi a batteria la fabbricazione
rappresenta circa tre quarti delle emissioni dell'intero ciclo di vita
{cite}`gupta2021chasing`.

I due tipi di dispositivo si ottimizzano in modi opposti. Nel centro dati si
minimizza l'energia per inferenza, e sostituire l'hardware con una generazione
più efficiente conviene anche dal punto di vista ambientale se le emissioni
evitate compensano il carbonio incorporato della scheda nuova prima della fine
della vita della vecchia. Indicata con $\Delta E_{\text{IT}}$ l'energia
risparmiata in un anno a parità di lavoro, il tempo di ripagamento è

$$
T_{\text{rip}} = \frac{C_{\text{incorporato}}^{\text{nuova}}}
{\Delta E_{\text{IT}} \cdot \text{PUE} \cdot I_{\text{rete}}},
$$

e la sostituzione conviene se $T_{\text{rip}}$ è più breve della vita residua
della scheda vecchia. Il tempo di ripagamento è inversamente proporzionale a
$I_{\text{rete}}$: su una rete a qualche decina di grammi per kilowattora si
allunga di un ordine di grandezza rispetto a una rete a carbone. È la stessa
leva della scelta del luogo in cui si esegue il lavoro. Sull’*edge*, invece,
[si ottimizza la longevità]{.pt-matita}: un modello che continua a funzionare
su hardware vecchio evita una sostituzione, e le emissioni di quella
sostituzione superano quelle di anni di funzionamento.

`````

## Che cosa si può fare, e che cosa non funziona

Le leve per ridurre l'impronta di un modello sono cinque. Le prime tre vengono
dal lavoro di Patterson e colleghi, e seguono l'ordine di ampiezza che le loro
misure indicano. La prima è la scelta del modello: una miscela di esperti,
oppure un modello più piccolo, purché basti allo scopo. Seguono il luogo in cui
si esegue il lavoro, cioè quanto è pulita l'elettricità di quella rete, e la
macchina, costruita apposta o generica.

Le altre due leve non compaiono nelle misure di Patterson. Una è l'ora in cui
si esegue il lavoro: ciò che può aspettare si sposta nei momenti in cui la rete
è pulita. L'altra è il modo in cui è scritto il codice, e la sua efficacia
dipende dal carico: è grande dove il carico è limitato dalla memoria, piccola
dove è limitato dal calcolo. Resta fuori l'ultima delle leve di Patterson, la
qualità dell'edificio, perché a sceglierla non è chi costruisce il modello ma
chi costruisce il centro dati.

L'efficienza, da sola, non basta a ridurre i consumi totali, perché quando un
servizio costa meno lo si usa di più. È l’**effetto di rimbalzo** (*rebound
effect*). Il suo caso estremo, in cui il consumo totale addirittura cresce, è
il paradosso di Jevons, dal nome dell'economista che nel 1865 notò come le
macchine a vapore più efficienti avessero fatto crescere il consumo di carbone
in Inghilterra invece di ridurlo. Negli ultimi anni il risparmio
sull'addestramento è stato spesso reinvestito in modelli più grandi, anziché
tradursi in un consumo minore.

Il rimbalzo, però, non è una legge, e c'è almeno un caso su larga scala in cui
l'efficienza ha assorbito la crescita. Lo ha misurato un gruppo guidato da Eric
Masanet, che nel 2020 ha ricalcolato su *Science* quanta elettricità consumano
i centri dati del mondo {cite}`masanet2020recalibrating`.
Fra il 2010 e il 2018 quel consumo è cresciuto di circa il sei per cento,
mentre le istanze di calcolo sono cresciute del 550 per cento: in otto anni il
mondo ha chiesto ai centri dati più di sei volte il lavoro, e il loro consumo è
salito di poco.

Si tratta comunque di un caso solo, e precede l'ondata dei grandi modelli. Per
gli anni successivi le stime vengono dall'Agenzia internazionale dell'energia:
nel 2024 i centri dati del mondo hanno consumato circa 415 TWh, l’1,5%
dell'elettricità mondiale, e nello scenario di base arrivano a circa 945 TWh
nel 2030, più del doppio {cite}`iea2025energy`. Messe insieme, le due serie
mostrano che [l'efficienza può assorbire la crescita, ma non garantisce di
farlo]{.pt-matita}.

Quasi tutte le cifre pubblicate su questo tema sono stime, ottenute da ipotesi
su hardware, utilizzo e mix energetico che gli autori raramente dichiarano per
intero. Per questo confrontare le cifre di due lavori diversi significa quasi
sempre confrontare due insiemi di ipotesi, non due sistemi. Una misura
affidabile si fa sul proprio sistema, con i contatori dell'hardware che si usa,
come per la latenza; tutto il resto dà soltanto un ordine di grandezza.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Prendere un numero dalla memoria esterna richiede più di cento volte
  l'energia di una moltiplicazione. Dove vada a finire la maggior parte
  dell'energia dipende però da quanti calcoli si fanno per ogni numero preso, e
  la soglia sta attorno ai centoquaranta (contando come un calcolo solo una
  moltiplicazione con la sua somma). La generazione di una parola alla volta
  sta molto sotto la soglia, e lì la corrente se ne va nei viaggi verso la
  memoria, come il tempo nella {doc}`memoria di una
  GPU </GPU/gerarchia-memoria>`: chi toglie viaggi va più veloce e consuma
  meno. La lettura di un prompt lungo e l'addestramento stanno invece sopra la
  soglia, e lì ridurre i viaggi cambia poco.
- L'impronta finale è il prodotto di tre fattori: l'energia consumata dalle
  macchine, il PUE dell'edificio (il rapporto fra il consumo totale e quello
  delle macchine: fra 1,1 e 1,3 in uno moderno, oltre 2 in uno vecchio) e
  quanto inquina l'elettricità della rete. Quest'ultimo fattore cambia di dieci
  volte e più fra un luogo e l'altro e di alcune volte fra un'ora e l'altra
  della stessa rete, e cambia anche secondo il metodo con cui lo si conta. Il
  PUE, però, è una media su tutto l'edificio e su tutto l'anno: attribuirlo per
  intero a un singolo lavoro ne sovrastima il consumo.
- Quando il modello resta in servizio a lungo, rispondere alle richieste
  consuma più energia che addestrarlo: rimpicciolire il modello, servire più
  richieste in una volta sola e riusare ciò che è già stato calcolato sono leve
  ambientali oltre che economiche.
- Un chip ha già un'impronta prima di essere acceso, dovuta alla
  fabbricazione. Per un acceleratore che lavora senza sosta è la parte minore,
  e tanto più piccola quanto più inquina la sua corrente; per un oggetto che si
  accende di rado è la parte dominante. Nel primo caso conviene consumare meno,
  e cambiare scheda se le emissioni della corrente risparmiata superano quelle
  della fabbricazione della nuova prima che la vecchia arrivi a fine vita; nel
  secondo conviene far durare il dispositivo più a lungo.
- Le cifre pubblicate sono quasi tutte stime, basate su ipotesi che raramente
  vengono dichiarate: una misura affidabile si fa sul proprio sistema.
  L'efficienza da sola, poi, non basta a far scendere i consumi, perché il
  risparmio tende a essere reinvestito in modelli più grandi anziché tradursi
  in un consumo minore. È però solo una tendenza, e almeno una volta
  l'efficienza ha assorbito quasi tutta la crescita.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Quando l’intensità aritmetica è bassa, l'energia non se ne va nei calcoli ma
  nel movimento dei dati. L'energia di una lettura dalla DRAM supera di oltre
  due ordini di grandezza quella di una moltiplicazione-accumulo
  {cite}`horowitz2014computing` (un accesso a una piccola memoria *on-chip* è
  dello stesso ordine dell'aritmetica), e la soglia cade attorno a $70$
  FLOP/byte con dati a 32 bit, fra cento e duecento circa a 16 bit: il decode
  sta molto sotto, il prefill e l'addestramento stanno sopra. È il roofline
  della {doc}`memoria di una GPU </GPU/gerarchia-memoria>`, applicato
  all'energia. Nel decode l'energia per token è $(M_w/b +
  n_{\text{ctx}}m_{\text{kv}})\,e_{\text{byte}} + 2N_p\,e_{\text{FLOP}}$: il
  batch divide il termine dei pesi, non quello della cache.
- La catena completa è $\text{gCO}_2\text{e} = E_{\text{IT}} \times \text{PUE}
  \times I_{\text{rete}}$: il PUE misura i consumi ausiliari dell'edificio (da
  $1{,}1$ a oltre $2$, dovuti in gran parte al raffreddamento), l’intensità di
  rete varia di oltre un ordine di grandezza fra luoghi, e di alcune volte fra
  le ore della stessa rete, e va dichiarata (media della rete, oraria o
  marginale, contrattuale). Il PUE però è una media annuale di struttura:
  applicato a un singolo carico ne sovrastima il consumo, perché una parte dei
  consumi ausiliari è fissa.
- Quando il modello resta a lungo in servizio, l'inferenza consuma più
  dell'addestramento (a Google, nel 2019-2021, circa tre quinti dell'energia del
  machine learning {cite}`patterson2022plateau`): quantizzazione e potatura,
  *batching*, cache del prefisso e distillazione (se il servizio dura abbastanza
  da compensare l'addestramento del modello piccolo) sono leve ambientali oltre
  che economiche.
- Il carbonio incorporato (fabbricazione) è minoritario per un acceleratore
  molto usato (il 22% nell'addestramento di BLOOM, su una rete pulita
  {cite}`luccioni2023estimating`) e dominante per un dispositivo poco usato: là
  si ottimizza il joule, e si sostituisce l'hardware se
  $T_{\text{rip}} = C_{\text{incorporato}}^{\text{nuova}}/(\Delta E_{\text{IT}}\,\text{PUE}\,I_{\text{rete}})$
  è più breve della vita residua; qui si ottimizza la durata.
- Le cifre pubblicate sono stime basate su ipotesi spesso implicite: una misura
  affidabile si fa sul proprio sistema. L'efficienza da sola, poi, non basta,
  perché il risparmio tende a essere reinvestito in modelli più grandi
  (l'effetto di rimbalzo). Non accade sempre: fra il 2010 e il 2018 il consumo
  elettrico dei centri dati è cresciuto del sei per cento a fronte di un carico
  moltiplicato per più di sei {cite}`masanet2020recalibrating`. Per il 2030,
  però, l'IEA stima un consumo più che doppio rispetto al 2024
  {cite}`iea2025energy`.
```
`````

Con l'energia, la sorveglianza di un servizio ha sotto controllo tutte le
grandezze che lo descrivono. Dice che cosa è cambiato (l'errore è salito, i
dati in arrivo non somigliano più a quelli di prima, il tempo è trascorso in
fila invece che nel prefill, la corrente per richiesta è cresciuta) e, grazie
alle tracce del gateway, anche dove. Non dice però su che cosa il modello si
basi per rispondere, e un modello può funzionare per la ragione sbagliata
finché i dati non cambiano. È la domanda del {doc}`capitolo
sull'interpretabilità
</Interpretabilita/overview>`, che prova a guardare dentro il modello invece che
intorno a esso.