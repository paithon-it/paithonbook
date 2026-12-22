---
titolo_ricerca: "Capacità e costo: quante repliche accendere"
descrizione: "Come si dimensiona un servizio di inferenza: quanto regge una
  replica, quali metriche guardare, il tempo di avvio, il costo di un token e
  l'uso della GPU."
---
# Quante repliche accendere: la capacità e il suo prezzo

Il 4 luglio 1990, allo stadio delle Alpi di Torino, la semifinale dei Mondiali
fra Inghilterra e Germania Ovest si decide ai rigori. In Inghilterra la partita
è seguita da milioni di persone, e nei minuti successivi all'ultimo tiro molte
di loro fanno la stessa cosa: si alzano dal divano e accendono il bollitore per
il tè. La domanda sulla rete elettrica inglese sale di 2.800 megawatt, cioè di
2,8 milioni di kilowatt, l'equivalente di più di novecentomila bollitori da tre
kilowatt accesi quasi nello stesso istante. Gli ingegneri chiamano questo
fenomeno *TV pickup*, e quello della partita di Torino è ancora citato come il
più grande mai registrato.

La National Grid, la società che gestisce la rete, ha raccontato come ci si
prepara a questi minuti. Un gruppo di statistici consulta i palinsesti
televisivi per prevedere i picchi (le partite decisive, le puntate più attese
delle serie più viste). Prima del fischio finale si chiede alle centrali di
produrre sotto il loro massimo, in modo che abbiano un margine da offrire
subito. Nel Galles c'è poi la centrale di Dinorwig, che tiene l'acqua in un lago
in cima a una montagna e la fa scendere quando serve: con le turbine già in
rotazione, passa da zero a 1.320 megawatt in dodici secondi. Tanta preparazione
è necessaria perché la corrente va prodotta nell'istante in cui viene consumata,
mentre una centrale a carbone spenta impiega ore per arrivare a regime: accesa
quando la domanda è già salita, entra in servizio troppo tardi.

Un servizio che risponde alle richieste con un modello ha lo stesso problema,
aggravato da una differenza: le sue centrali sono schede grafiche noleggiate a
ore, e una scheda accesa ma inattiva costa quanto una che lavora. L'unità con
cui si ragiona è la **replica**, una copia completa del servizio: il modello
caricato sulle sue schede, raggiungibile al proprio indirizzo (*endpoint*) e
pronto a rispondere. Il traffico non è mai costante (di giorno cresce, di notte
cala, e ogni tanto qualcosa lo fa salire di colpo), e per questo il numero di
repliche da tenere accese va deciso di continuo.

Per prendere bene questa decisione bisogna sapere quattro cose: quanto traffico
sostiene una replica; quale grandezza osservare per capire che ne servono di
più; quanto tempo passa fra la richiesta di una replica nuova e il momento in
cui è pronta; e quanto costa ogni token servito dalle repliche accese, un costo
che dipende anche da quanta parte di ciascuna scheda si usa davvero.

## Quanto regge una replica

Il punto di partenza è la **capacità** di una replica, il numero massimo di
richieste al secondo che la replica riesce a servire rispettando le promesse. È
il goodput di {doc}`Misurare un servizio </MLOps/metriche-di-servizio>` visto al
contrario: invece di chiedersi quante richieste la replica serve bene a un dato
carico, si cerca il carico più alto al quale la replica le serve ancora bene
quasi tutte. Questo numero non si calcola ma si misura: si invia alla replica
traffico simulato e lo si aumenta finché le promesse smettono di essere
rispettate. Quanto la misura sia attendibile dipende da come si genera questo
traffico.

`````{tab} Elementare

Un panettiere vuole sapere quanti clienti riesce a servire al suo bancone, e
chiede a dieci amici di fare i clienti per una mattina. Gli amici sono gentili:
ciascuno entra, compra, esce, e torna a mettersi in fila solo dopo essere stato
servito. Se il panettiere rallenta, rallentano anche loro, perché nessuno
rientra prima di aver avuto il suo pane. In fila non ci sono mai più di dieci
persone, l'attesa resta ragionevole, e il panettiere conclude che il bancone
regge. Non vedrà però mai i clienti che, in una mattina vera, sarebbero entrati
mentre lui era in affanno. Nella prova quei clienti non esistono, perché ogni
amico, finché aspetta il suo pane, non può entrare una seconda volta.

I clienti veri entrano quando vogliono, senza guardare se nel negozio c'è ressa.
Se il panettiere rallenta, la fila si allunga, e continua ad allungarsi finché
lui non torna a servire più in fretta di quanto la gente entri. Il bancone è lo
stesso, ma la prova con gli amici e una mattina vera misurano cose diverse: la
prima quanto è veloce il panettiere con dieci persone davanti, la seconda se
riesce a stare al passo quando ne entrano due al minuto.

Una prova corretta, quindi, fa entrare i clienti a un ritmo fissato, due al
minuto, poi tre, poi quattro, e per ogni ritmo conta quanti di loro escono entro
il tempo promesso. Il primo quarto d'ora si tralascia, perché la fila si sta
ancora formando, e si contano abbastanza clienti da non farsi ingannare da una
mezz'ora fortunata. Finché il bancone tiene il passo con gli arrivi, la quota
dei clienti serviti in tempo resta alta; poi, a un certo ritmo, crolla, perché
da lì in avanti la fila si allunga senza più accorciarsi. [La capacità è
l'ultimo ritmo prima del crollo, e si lavora con un margine al di
sotto]{.pt-matita}, perché vicino a quel ritmo basta una mattina storta per far
crollare la quota.

I clienti finti, inoltre, devono comprare come quelli veri. Dieci persone che
chiedono una rosetta ciascuna non dicono niente di un sabato in cui ci sono le
torte da ritirare; allo stesso modo, con i modelli, cento domande di una riga
non dicono niente di una giornata in cui si devono riassumere documenti.

La prova con gli amici resta quella giusta in un caso solo: quando i clienti
sono sempre gli stessi dieci, e ciascuno torna solo dopo essere stato servito. È
il caso di un forno che rifornisce un ufficio con dieci fattorini, ognuno dei
quali torna al bancone solo dopo aver consegnato il pane precedente. Con i
modelli, l'equivalente è un programma che tiene aperte dieci richieste alla
volta e ne invia una nuova solo dopo aver ricevuto una risposta: per un
programma così, la prova con gli amici misura ciò che gli succederà.

`````

`````{tab} Superiore

Un generatore di carico si dice **a ciclo chiuso** (*closed loop*) quando
mantiene $N_u$ utenti virtuali, ciascuno dei quali invia la richiesta successiva
solo dopo aver ricevuto la risposta alla precedente e atteso un tempo di pausa
$T_{\text{pausa}}$. Si dice **a ciclo aperto** (*open loop*) quando genera gli
arrivi con un processo indipendente dalle risposte, per esempio un processo di
Poisson di tasso $\lambda$. Sullo stesso server le due classi di generatori si
comportano in modo radicalmente diverso {cite}`schroeder2006open`. Nel ciclo
chiuso vale la legge del tempo di risposta interattivo,

$$
\lambda = \frac{N_u}{W + T_{\text{pausa}}},
$$

dove $W$ è il tempo di permanenza medio di una richiesta, lo stesso che compare
nella legge di Little. Se il server rallenta, $W$ cresce e il tasso d'arrivo
diminuisce di conseguenza, mentre il numero di richieste nel sistema non supera
mai $N_u$: il generatore si adegua al server invece di metterlo alla prova. Le
richieste che avrebbero trovato una coda lunga, e che in produzione
arriverebbero comunque, non vengono mai inviate, e le loro latenze mancano dal
campione. È ciò che Gil Tene ha chiamato *coordinated omission*. In ciclo
aperto, al contrario, oltre la saturazione non si raggiunge un regime, e il
numero di richieste nel sistema cresce senza limite.

La capacità di una replica si definisce allora in ciclo aperto. Si fa variare
$\lambda$ su una griglia di valori (lo *sweep*), per ciascun valore si misura la
frazione di richieste che rispettano le soglie su TTFT e TPOT, e si pone

$$
\mu^\ast = \max\,\{\lambda : \text{conformità}(\lambda) \ge 0{,}9\},
$$

dove la quota richiesta è quella fissata dalla promessa. È la variante duale
del goodput, ed è la grandezza su cui si dimensiona il servizio. Perché sia
significativa servono tre condizioni. In primo luogo, la conformità a un dato
$\lambda$ dipende dalla distribuzione congiunta delle lunghezze dei prompt e
delle risposte, quindi lo sweep si esegue riproducendo un campione del traffico
reale, e non inviando richieste tutte uguali. In secondo luogo, per ogni
$\lambda$ si scartano i secondi di riscaldamento, durante i quali la coda si
sta ancora formando, e si misura su una finestra di almeno qualche migliaio di
richieste. La conformità è infatti una frequenza, e su 200 richieste una quota
del 90% ha uno scarto tipo di $\sqrt{0{,}9 \cdot 0{,}1/200} \approx 2$ punti, e
di più nella realtà, perché le richieste vicine nel tempo trovano la stessa
coda e non sono indipendenti.

Infine, vicino a $\mu^\ast$ la curva di conformità è ripida, come mostra il
caso della coda M/M/1. Detto $\mu$ il tasso di servizio grezzo della replica,
il tempo di permanenza ha distribuzione esponenziale di parametro
$\mu-\lambda$, e la conformità a una soglia $\tau$ vale $1 -
e^{-(\mu-\lambda)\tau}$; per la quota del 90% si ottiene $\mu^\ast = \mu - \ln
10/\tau$. Con $\mu = 10$ richieste al secondo e $\tau = 1$ s, ad esempio,
$\mu^\ast$ vale $7{,}7$, e basta salire a $9$ perché la conformità scenda dal
90% al 63%. Poiché la curva è così ripida, [si opera a una frazione di
$\mu^\ast$, non a $\mu^\ast$]{.pt-matita}.

La M/M/1 resta comunque un modello didattico: serve una richiesta alla volta,
con tempi esponenziali, mentre una replica con continuous batching ne serve
molte insieme e deve rispettare due soglie, una sul TTFT e una sul TPOT. Il
modello dà la forma della curva, ripida vicino alla saturazione, ma il valore di
$\mu^\ast$ va misurato.

Il ciclo chiuso, d'altra parte, è il modello corretto quando la popolazione dei
richiedenti è fissa, come in un lavoro batch con $N_u$ worker o in un agente che
non lancia la chiamata successiva prima di aver ricevuto la risposta. In questi
casi il ciclo aperto simulerebbe un sovraccarico che non può verificarsi.

`````

## Che cosa guardare

Misurata la capacità, il numero di repliche sembra discendere da una regola
ovvia. Se arrivano $\lambda$ richieste al secondo (il tasso d'arrivo) e una
replica ne serve $\mu^\ast$ (la capacità, con l'asterisco a ricordare che è il
massimo compatibile con le promesse), il numero di repliche necessarie è
$\lambda/\mu^\ast$, arrotondato per eccesso. Ad esempio, con sessanta richieste
al secondo e repliche da otto il rapporto vale 7,5, e servono otto repliche.

Il tasso $\lambda$, però, non è noto in anticipo. Il sistema che decide quante
repliche tenere accese, detto **autoscaler**, non lo misura direttamente, ma si
regola su un'altra grandezza che ne dipende: ogni pochi secondi ne legge il
valore, lo confronta con un valore bersaglio e aggiunge o toglie repliche. È un
anello di controllo, che misura, confronta, corregge e ricomincia, e il
controllo non può essere migliore della grandezza che osserva.

`````{tab} Elementare

Nella sala di controllo della rete elettrica il numero più importante di tutti
è la frequenza. La corrente di casa oscilla cinquanta volte al secondo, perché
a dare quel ritmo sono i generatori delle centrali, che girano tutti in
sincronia. Se per un attimo la domanda supera la produzione, l'energia che
manca viene sottratta alla rotazione stessa: i generatori rallentano, e la
frequenza scende sotto i cinquanta. Se la produzione supera la domanda, la
frequenza sale. [La frequenza non dice quanto lavora una centrale, ma se
domanda e offerta sono in equilibrio]{.pt-matita}.

Sembrerebbe più naturale guardare quanto lavora ciascuna centrale, ma non
servirebbe. Una centrale al massimo può coprire la domanda fino all'ultimo
megawatt oppure restare indietro di mille, e in tutti e due i casi il suo
indicatore segna «al massimo».

Con un modello succede la stessa cosa, in forma più grave. Il contatore d'uso
della scheda registra per quanta parte del tempo c'è almeno un calcolo in corso,
piccolo o grande che sia. Con il continuous batching, appena c'è anche una sola
richiesta, un calcolo in corso c'è sempre: il contatore segna il pieno sia con
una conversazione aperta sia con sessanta.

Nel servizio sono due numeri a svolgere il ruolo della frequenza. Il primo è la
fila delle richieste che aspettano un posto nel batch: se si allunga, arrivano
più richieste di quante se ne servano. Il secondo è il numero totale di
richieste aperte, in fila o già in lavorazione: sale e scende con il traffico
anche quando la fila è vuota, ed è questo numero a segnalare quando le repliche
sono troppe.

Resta da stabilire come reagire, e la regola è proporzionale. Si fissa quante
richieste aperte deve avere ogni replica, poniamo dieci. Il numero non si
sceglie a caso: si contano le richieste aperte in una replica che lavora alla
sua capacità, misurata con la prova del panettiere, e si toglie un margine.
Nessuno, del resto, fa girare le centrali al cento per cento: il margine
lasciato sotto il massimo è ciò che assorbe il bollitore in più. Se con quattro
repliche le richieste aperte sono ottanta, venti per replica, il doppio del
bersaglio, si portano le repliche da quattro a otto; se sono dieci e mezza per
replica, appena sopra le dieci, non si cambia niente.

Quando il traffico sale, si aggiungono repliche subito, perché ogni minuto di
ritardo è un minuto di clienti in fila. Quando scende, si tolgono piano, solo
dopo aver visto il traffico basso per qualche minuto consecutivo, perché chi
spegnesse a ogni calo passerebbe la giornata a spegnere e riaccendere. Chi ha
già chiesto tre repliche e le sta aspettando, poi, non ne chiede altre tre solo
perché nel frattempo la fila è ancora lunga: quelle tre sono già in arrivo, come
le centrali che la sala di controllo ha già chiamato.

`````

`````{tab} Superiore

Siano $\mu^\ast$ la capacità di una replica e $\lambda(t)$ il tasso d'arrivo.
Le repliche necessarie sono $N_r^\ast(t) = \lceil
\lambda(t)/(\rho^\ast\mu^\ast) \rceil$, dove $\rho^\ast < 1$ è l'utilizzazione
bersaglio, espressa come frazione di $\mu^\ast$. Il margine $1-\rho^\ast$ tiene
il sistema lontano dalla zona in cui la conformità precipita e, ancora più in
là, dalla saturazione della coda M/M/1 di {doc}`Servire un
modello </MLOps/deployment-e-serving>`, dove la latenza esplode. L'autoscaler
non conosce il $\lambda$ dei prossimi minuti, e nemmeno il valore di $\mu^\ast$
sul mix di richieste attuale: invece di stimarli, corregge il numero di
repliche finché una metrica, che dipende dal carico del momento e dalla
capacità, non torna al suo bersaglio. Lo schema dell'autoscaler orizzontale di
Kubernetes, che si è imposto come riferimento, è un controllo proporzionale sul
rapporto fra metrica e bersaglio,

$$
N_r' = \left\lceil N_r \cdot \frac{\text{metrica}}{\text{bersaglio}}
\right\rceil,
$$

dove $N_r$ sono le repliche accese e $N_r'$ quelle raccomandate. Il controllore
non interviene finché $|\text{metrica}/\text{bersaglio} - 1|$ non supera una
tolleranza, che per default vale 0,1.

Il punto decisivo è la scelta della metrica. L'utilizzazione che `nvidia-smi`
espone come `utilization.gpu` è la frazione del periodo di campionamento in cui
almeno un kernel era in esecuzione. Con il continuous batching questa grandezza
vale quasi il 100% già con una sola sequenza, non distingue fra un batch da 1 e
uno da 64, e satura molto prima che la replica raggiunga la capacità. [Serve
una grandezza che cresca con lo squilibrio fra arrivi e servizio]{.pt-matita}.

Per la legge di Little il numero di richieste in volo per replica è
$L_r = \lambda W / N_r$, e finché le promesse sono rispettate $W$ varia poco:
$L_r$ è proporzionale al carico, e un bersaglio sulla concorrenza segue
$\lambda$. Come bersaglio, la concorrenza ha un vantaggio rispetto a $\lambda$,
perché pesa ogni richiesta per la sua durata: $\mu^\ast$, espressa in richieste
al secondo, cambia con il mix delle lunghezze, mentre la concorrenza che una
replica può sostenere cambia molto meno. Ancora più diretta è la lunghezza della
coda d'attesa $L_q$: la coda è stabile se e solo se $\lambda < N_r\mu$, e al di
sopra cresce senza limite. I motori di serving espongono anche l'occupazione
della KV cache, che anticipa il momento in cui lo scheduler dovrà rimuovere
delle sequenze. Strumenti come KEDA portano metriche di questo tipo (la
lunghezza di una coda di messaggi, un contatore del servizio) dentro lo stesso
anello di controllo.

Il bersaglio sulla concorrenza si ricava dalla capacità misurata. Per la legge
di Little, una replica che lavora a $\rho^\ast\mu^\ast$ richieste al secondo,
con permanenza media $\bar W$, ha in volo

$$
L^\ast = \rho^\ast\,\mu^\ast\,\bar W
$$

richieste. Con $\mu^\ast = 8$ richieste al secondo, $\rho^\ast = 0{,}8$ e una
permanenza di circa otto secondi (risposte da 320 token generate a 40 token al
secondo, i valori dell'esempio sul costo per token), il bersaglio è
$0{,}8 \cdot 8 \cdot 8 \approx 51$ richieste in volo per replica.

Due elementi completano il controllore: una non linearità e un ritardo. La non
linearità è un'isteresi asimmetrica. Aumentare le repliche troppo tardi provoca
violazioni degli SLO, mentre ridurle troppo presto obbliga a un'accensione in
più; per questo, con il comportamento di default, Kubernetes sale subito (fino
al raddoppio o a quattro repliche in più, il maggiore dei due, ogni 15 secondi)
e scende solo fino al massimo delle raccomandazioni degli ultimi 300 secondi,
la cosiddetta *finestra di stabilizzazione*.

Il ritardo nasce dall'avvio: una replica richiesta al tempo $t$ è pronta a
$t + T_{\text{avvio}}$. Un controllore che non conta le repliche in arrivo
continua a leggere una metrica sopra il bersaglio e a chiederne altre, con la
sovraelongazione tipica dei sistemi con ritardo. Per le metriche misurate su
ciascuna replica, Kubernetes attenua la salita contando nella media le repliche
non ancora pronte come se avessero consumo zero. Con una metrica esterna, come
la lunghezza di una coda, e in un controllore su misura, le repliche in arrivo
vanno contate a parte.

`````

## Il tempo di accendere

Il ritardo è ciò che rende difficile il controllo. Fra la chiamata di una
replica nuova e la prima richiesta che questa serve passano quattro attese, una
dopo l'altra. Prima bisogna ottenere una macchina dotata di schede. Poi si
scarica l'immagine del container, il pacchetto sigillato che contiene il
programma e tutto ciò che gli serve, come in
{doc}`Servire un modello </MLOps/deployment-e-serving>`. In seguito si caricano
i pesi nella memoria delle schede; i pesi si trovano dentro l'immagine, oppure
in un volume separato quando sono troppo grandi per starci. Infine c'è il
riscaldamento, durante il quale il programma prepara i calcoli per quella scheda
e riserva la memoria per la KV cache. Il tempo complessivo prende il nome di
**avvio a freddo** (*cold start*). Quando la macchina è già disponibile e i pesi
arrivano dalla rete, per un modello grande quasi tutto questo tempo se ne va nel
caricamento dei pesi, una questione di byte da trasferire e di banda
disponibile.

`````{tab} Elementare

Una centrale a carbone spenta resta improduttiva per ore: prima di produrre il
primo watt bisogna scaldare tonnellate d'acqua e d'acciaio, e il tempo
necessario dipende da quanto materiale c'è da scaldare e da quanto calore si
riesce a fornirgli. Dinorwig, al contrario, parte in una dozzina di secondi
perché non deve scaldare niente: l'acqua è già lassù, nel lago in cima alla
montagna, e per produrre basta aprire le paratoie.

Una replica nuova può somigliare all'una o all'altra, a seconda di dove si
trovano i suoi pesi, i miliardi di numeri del modello che vanno portati nella
memoria della scheda. Il tempo di caricamento è la quantità di dati divisa per
la velocità del tubo da cui arrivano. Un modello da settanta miliardi di numeri,
scritti con due byte ciascuno, occupa 140 gigabyte. Da un archivio in rete che
trasmette un gigabyte al secondo servono 140 secondi, più di due minuti; dal
disco della stessa macchina ne servono una ventina; dalla memoria del computer
che ospita la scheda, meno di tre. Tenere i pesi vicini alla scheda è il modo
per trasformare la centrale a carbone in Dinorwig.

La sala di controllo ha poi le sue contromisure. Tiene alcune centrali accese
sotto il massimo, pronte a salire: è la riserva, e costa anche quando non serve.
Legge il palinsesto: se si sa che la partita finisce alle nove e mezza, le
centrali si preparano prima, e il bollitore le trova pronte. E non spegne tutto
di notte, se al mattino il primo cliente non può aspettare che la caldaia vada a
regime: spegnere tutto fa risparmiare, ma chi arriva per primo subisce l'attesa
intera.

La quantità di riserva da tenere si ricava dalla rampa, cioè dalla velocità con
cui la domanda cresce. Se la domanda sale di cento megawatt al minuto e una
centrale impiega dieci minuti a partire, nel momento in cui la si chiama
bisogna avere già accesi mille megawatt in più, tanti quanti la domanda ne
aggiungerà durante l'attesa. [Una rampa lenta richiede poca riserva, mentre un
salto improvviso ne richiederebbe una grande quanto il salto
intero]{.pt-matita}, e nessuna riserva ragionevole basta a coprirlo. Una
centrale che parte in fretta come Dinorwig lo lascia scoperto soltanto per i
dodici secondi della sua partenza; a coprirlo del tutto senza pagare una
riserva simile è solo il palinsesto, che permette di vederlo arrivare.

`````

`````{tab} Superiore

Il tempo di avvio si scompone in

$$
T_{\text{avvio}} = T_{\text{macchina}} + T_{\text{immagine}} +
T_{\text{pesi}} + T_{\text{riscaldamento}},
\qquad T_{\text{pesi}} = \frac{M_w}{B_{\text{canale}}},
$$

dove $M_w$ sono i byte del checkpoint e $B_{\text{canale}}$ è la banda effettiva
del canale più lento attraversato. Per $N_p = 70 \cdot 10^9$ parametri in bf16
si ha $M_w = 2N_p = 140$ GB, che vanno comunque divisi su almeno due schede da
80 GB. Se tutto passa da un canale solo, il caricamento richiede 140 s da un
archivio di oggetti in rete a 1 GB/s, 20 s da un disco NVMe locale a 7 GB/s e
2,8 s dalla memoria dell'host attraverso un collegamento PCIe da circa 50 GB/s.
Con il parallelismo tensoriale su $g$ schede ciascuna carica $M_w/g$, e se i
canali non sono condivisi il termine si divide per $g$.

ServerlessLLM {cite}`fu2024serverlessllm` è costruito su questa gerarchia di
canali. Usa un formato di checkpoint pensato per essere letto in sequenza a
banda piena, un caricamento a più livelli (rete, SSD, memoria dell'host) e uno
scheduler che assegna l'istanza nuova alla macchina che tiene già i pesi più
vicino alle schede.

Il riscaldamento non è trascurabile: compilare e catturare i CUDA Graphs per le
dimensioni di batch previste può richiedere decine di secondi. La compilazione
si può conservare in cache fra un avvio e l'altro, la cattura dei grafi no, e
con i pesi già nella memoria dell'host il riscaldamento pesa molto più del
caricamento. Se poi occorre prima ottenere una macchina con le schede,
$T_{\text{macchina}}$ da solo può valere minuti.

In presenza di un ritardo $T_{\text{avvio}}$, per non violare le promesse la
capacità disponibile al tempo $t$ deve coprire il carico che arriverà mentre la
replica richiesta in quell'istante si accende:

$$
N_r(t)\,\rho^\ast\mu^\ast \;\ge\; \lambda(t + T_{\text{avvio}}) \;\approx\;
\lambda(t) + \dot\lambda(t)\,T_{\text{avvio}}.
$$

Un controllore reattivo conosce solo $\lambda(t)$, e per soddisfare la
condizione deve tenere una riserva di
$\lceil \dot\lambda_{\max} T_{\text{avvio}} / (\rho^\ast\mu^\ast) \rceil$
repliche, dove $\dot\lambda_{\max}$ è la rampa più ripida che si vuole
assorbire. [La riserva cresce dunque con il prodotto fra la ripidità della rampa
e il ritardo]{.pt-matita}.

Per un gradino di altezza $\Delta\lambda$ l'approssimazione al primo ordine non
vale più, e la condizione esatta richiede $\lceil
\Delta\lambda/(\rho^\ast\mu^\ast) \rceil$ repliche in più: una riserva finita,
ma grande quanto il salto, e da pagare per tutto il tempo in cui il salto
potrebbe arrivare. Accorciare $T_{\text{avvio}}$ riduce in proporzione la
riserva necessaria per le rampe, mentre per un gradino riduce la scopertura a
$T_{\text{avvio}}$, senza annullarla. Chi non vuole pagare la riserva intera
può annullarla soltanto con la conoscenza anticipata di $\lambda(t +
T_{\text{avvio}})$, ottenuta con una previsione della stagionalità giornaliera
o con un calendario degli eventi annunciati.

Lo **scale to zero** spegne tutte le repliche quando il
traffico si annulla: azzera così il costo dei periodi vuoti, ma aggiunge
$T_{\text{avvio}}$ al TTFT della prima richiesta che arriva dopo il silenzio.
Conviene quando i periodi vuoti durano molto più di $T_{\text{avvio}}$ e la
promessa sul TTFT tollera questo caso raro. Con un avvio che dura minuti e uno
SLO di mezzo secondo si tiene accesa almeno una replica calda.

`````

L'effetto del ritardo e della riserva si vede simulando una giornata intera. Il
traffico sale da 12 a 60 richieste al secondo, con il picco alle due del
pomeriggio, e poi ridiscende; alle nove di sera un evento ne aggiunge 30 tutte
insieme per venti minuti.
Ogni replica serve 8 richieste al secondo rispettando le promesse, e
l'autoscaler chiede tante repliche quante bastano a tenerle all’80% della
capacità. Per semplicità legge il traffico esatto di ogni minuto, come se la
fila glielo indicasse senza errore; aumenta le repliche appena serve, contando
quelle già in arrivo, e le riduce solo dopo cinque minuti di traffico basso. Da
una simulazione all'altra cambiano soltanto il tempo di avvio e la politica.

```{figure} ../figures/repliche-in-ritardo.svg
:name: fig-repliche-in-ritardo
:alt: "Due grafici affiancati. A sinistra, fermo, una giornata intera: la curva nera del traffico sale nel pomeriggio fino a sessanta richieste al secondo e ridiscende, e una scala teal, la capacità delle repliche accese, la segue da sopra con un margine; un rettangolo stretto segna l'ora attorno alle nove di sera. A destra quell'ora ingrandita si scopre da sinistra a destra: alle 21:00 il traffico salta di colpo a oltre quaranta richieste al secondo, la scala teal di chi insegue il traffico sale solo alle 21:08 e lascia sotto di sé una fascia terracotta, otto minuti scoperti in cui la capacità non basta, mentre una scala ocra tratteggiata, col calendario, sale nello stesso minuto del traffico, perché le sue repliche erano state chiamate otto minuti prima, e copre il salto."
:width: 100%

La giornata simulata e l'ora attorno all'evento delle nove. Chi insegue il
traffico vede il salto solo quando arriva, chiama allora le repliche e le ha
pronte otto minuti dopo: nel frattempo la capacità non basta. Con il calendario
le stesse repliche si chiamano otto minuti prima, e il salto le trova già
accese.
```

```python
import numpy as np

MU = 8.0          # richieste al secondo che una replica serve dentro le promesse
MIRA = 0.8        # l'autoscaler vuole ogni replica all'80% della sua capacità

# Una giornata, minuto per minuto: le richieste al secondo in arrivo. La gobba
# del pomeriggio è un polinomio e non un'esponenziale, così i conti sono solo
# somme e prodotti e danno gli stessi bit su qualunque processore.
minuto = np.arange(1440)
x = (minuto - 14 * 60) / 300
arrivi = 12 + 48 * np.clip(1 - x**2, 0, None) ** 2
evento = (minuto >= 21 * 60) & (minuto < 21 * 60 + 20)       # venti minuti di picco
arrivi = arrivi + 30 * evento

def servono(tasso, riserva):
    return int(np.ceil(tasso / (MIRA * MU))) + riserva

def giornata(nome, avvio, riserva=0, fisse=None, calendario=False):
    """Repliche minuto per minuto; ognuna è pronta `avvio` minuti dopo la chiamata."""
    pronte = np.zeros(1440, dtype=int)
    pagate = np.zeros(1440, dtype=int)             # anche quelle che si stanno avviando
    chiamate = []                                  # i minuti in cui saranno pronte
    n = fisse if fisse is not None else servono(arrivi[0], riserva)
    ultime = [n] * 5                               # le ultime cinque raccomandazioni
    for m in range(1440):
        n += chiamate.count(m)
        chiamate = [p for p in chiamate if p > m]
        if fisse is None:
            # si guarda il traffico di adesso; col calendario, anche quello di
            # fra `avvio` minuti, perché gli eventi annunciati si conoscono prima
            davanti = arrivi[min(m + avvio, 1439)] if calendario else 0
            voglio = servono(max(arrivi[m], davanti), riserva)
            ultime = ultime[1:] + [voglio]
            if voglio > n + len(chiamate):         # salire: subito
                chiamate += [m + avvio] * (voglio - n - len(chiamate))
            elif max(ultime) < n and not chiamate: # scendere: dopo cinque minuti
                n = max(ultime)
        pronte[m], pagate[m] = n, n + len(chiamate)
    capacita = pronte * MU
    oltre = np.maximum(arrivi - capacita, 0)
    servite = np.minimum(arrivi, capacita)
    # con una fila vera l'eccesso passa al minuto dopo: per quanti minuti resta?
    arretrato, in_fila = 0.0, 0
    for m in range(1440):
        arretrato = max(0.0, arretrato + (arrivi[m] - capacita[m]) * 60)
        in_fila += arretrato > 0
    print(f"{nome:<27}{pagate.sum() / 60:7.1f}{(oltre > 0).sum():7d}{in_fila:8d}"
          f"{oltre.sum() / arrivi.sum():8.2%}{servite.sum() / capacita.sum():7.1%}")

print(f"{'politica':<27}{'ore':>7}{'minuti':>7}{'in fila':>8}{'oltre':>8}{'uso':>7}")
giornata("sempre al picco", 0, fisse=int(np.ceil(arrivi.max() / MU)))
giornata("insegue, avvio in 1 min", 1)
giornata("insegue, avvio in 8 min", 8)
giornata("8 min, 3 repliche di scorta", 8, riserva=3)
giornata("8 min, col calendario", 8, calendario=True)

# quante repliche chiede il salto delle nove, con la mira dell'80%
print(f"\nrepliche chieste: {servono(arrivi[21 * 60 - 1], 0)} alle 20:59, "
      f"{servono(arrivi[21 * 60], 0)} alle 21:00")
```

```text
politica                       ore minuti in fila   oltre    uso
sempre al picco              192.0      0       0   0.00%  36.1%
insegue, avvio in 1 min       94.4      1       2   0.08%  73.5%
insegue, avvio in 8 min       94.4      8      20   0.63%  74.3%
8 min, 3 repliche di scorta  166.4      8       8   0.05%  42.0%
8 min, col calendario         96.1      0       0   0.00%  73.4%

repliche chieste: 2 alle 20:59, 7 alle 21:00
```

La colonna «ore» conta le ore di replica pagate nella giornata, comprese quelle
in cui una replica si sta avviando, perché la scheda è già noleggiata. La
colonna «minuti» conta i minuti scoperti, in cui le repliche pronte non bastano,
e «in fila» i minuti in cui restano richieste in attesa, se l'eccesso di un
minuto passa al successivo. La colonna «oltre» è la quota di richieste arrivate
quando non c'era posto (rimaste in fila oltre le promesse, o respinte), e «uso»
è l'uso medio, cioè le richieste servite divise per quelle che le repliche
pronte avrebbero potuto servire.

Tenere accese tutto il giorno le otto repliche del picco non lascia indietro
nessuna richiesta e costa 192 ore, con un uso del 36,1%: quasi due terzi della
capacità pagata restano inutilizzati. Questa politica, inoltre, non ha margine,
perché al picco le otto repliche lavorano al 94%; con lo stesso bersaglio
dell’80% usato dall'autoscaler ne servirebbero dieci.

Inseguire il traffico dimezza le ore pagate, che scendono a 94,4, e porta l'uso
attorno al 74%. L'evento delle nove, però, arriva tutto insieme, e ogni minuto
di avvio diventa un minuto scoperto: con un avvio da un minuto se ne perde uno,
con un avvio da otto se ne perdono otto ({numref}`fig-repliche-in-ritardo`). Con
l'avvio da otto minuti lo 0,63% delle richieste della giornata arriva quando non
c'è posto, mentre le ore pagate restano le stesse dell'avvio da un minuto.

Tre repliche di scorta, accese per tutta la giornata, riducono la quota di
richieste senza posto allo 0,05%, al prezzo di 72 ore in più (166,4 contro 94,4,
cioè tre repliche per ventiquattr'ore), ma i minuti scoperti restano otto. La
scorta è stata scelta di proposito più piccola del salto: l'evento fa passare le
repliche necessarie da due a sette, cinque in più, mentre le cinque accese prima
delle nove (le due della sera più le tre di scorta) servono 40 richieste al
secondo contro le 42 dell'evento.

Il calendario elimina la scopertura quasi senza costi aggiuntivi, 96,1 ore
contro 94,4, perché accende le repliche otto minuti prima di un evento noto in
anticipo. Questo vale però solo per gli eventi annunciati. Per quelli che
nessuno ha messo in calendario, un avvio più corto accorcia la scopertura senza
eliminarla, e la elimina soltanto una scorta sufficiente a coprire il salto
(nell'esempio quattro repliche: con le due già accese fanno sei, che servono 48
richieste al secondo contro le 42 dell'evento).

Il calcolo dei minuti scoperti considera ogni minuto separatamente, come se le
richieste in eccesso sparissero. Con una fila vera, che le conserva, la
scopertura dura di più, come mostra la colonna «in fila»: con l'avvio da otto
minuti restano richieste arretrate per venti minuti, perché dopo il salto le
repliche nuove devono smaltire anche l'arretrato; con l'avvio da un minuto, per
due minuti.

## Quanto costa un token

Le ore di replica sono l'unità giusta per misurare la spesa, perché le schede
si pagano a ore: una replica accesa costa la stessa cifra per ogni ora in cui
resta accesa, qualunque lavoro svolga. Il costo di un token, che è la grandezza
con cui un servizio si vende e si confronta con gli altri, è quindi il rapporto
fra il costo di un'ora e il numero di token serviti in quell'ora. Il
denominatore di questo rapporto dipende da come si dimensionano e si gestiscono
le repliche.

`````{tab} Elementare

Una centrale di punta, una di quelle che si accendono solo nelle ore di massima
domanda, vende la corrente più cara di tutte. Il combustibile le costa spesso
più che alle altre, ma la ragione principale è un'altra: l'impianto va pagato
tutto l'anno, mentre la centrale lavora soltanto poche centinaia di ore. Il
costo dell'impianto si divide su poche ore, e ogni kilowattora ne porta con sé
una quota grande.

Con le schede il calcolo è lo stesso, ed è per questo che nella giornata
simulata la colonna dell'uso conta più delle altre. Prendiamo una replica su una
scheda sola, che costa due euro l'ora (un valore scelto per l'esempio, non un
prezzo di listino) e che, a pieno carico, genera 2.560 token al secondo. In
un'ora ne produce 9,2 milioni, e un milione di token le costa 2 diviso 9,2,
circa 21,7 centesimi.

Se la replica lavora al 36%, come succede a chi tiene accese tutto il giorno le
repliche del picco, gli stessi due euro si dividono per poco più di un terzo dei
token, e un milione di token costa 21,7 diviso 0,36, cioè 60 centesimi. [Il
modello e la scheda sono gli stessi: sono cambiate soltanto le ore pagate mentre
la replica restava ferma]{.pt-matita}.

Esiste poi un modo di pagare meno l'ora, che la rete elettrica conosce già:
un'acciaieria può acquistare corrente interrompibile, la paga meno, e in cambio
accetta che il gestore gliela tolga con un preavviso brevissimo quando la rete
è in difficoltà. È un contratto che conviene a chi sa fermarsi senza rovinare
il lavoro in corso. Le schede prerilasciabili, che il fornitore può riprendersi
quando gli servono, sono la stessa offerta: costano molto meno, e chi le
noleggia accetta di restituirle con qualche secondo o qualche minuto di
preavviso. Per un servizio che risponde, il lavoro in corso sono le
conversazioni aperte, con tutti i loro appunti: se la scheda viene ripresa,
quelle risposte vanno ricominciate su un'altra, e chi aspettava deve aspettare
di più, fino al doppio se la risposta era quasi finita.

Per decidere se conviene, si confronta lo sconto con il lavoro da rifare. Con
uno sconto del 60% si paga il 40% del prezzo, cioè 0,4; se il 10% del lavoro va
perso, ne arriva a buon fine il 90%, cioè 0,9. Un token servito costa allora 0,4
diviso 0,9, il 44% del prezzo pieno, e la scelta conviene. Con uno sconto del
20% e metà del lavoro perso, il rapporto è 0,8 diviso 0,5, il 160%, e non
conviene. Il lavoro perso si riduce usando il preavviso per mettere in salvo
quello in corso: si annota fin dove era arrivata ciascuna risposta, per
riprenderla da quel punto. In ogni caso, sotto le schede prerilasciabili resta
sempre una base di schede normali capace di coprire il traffico minimo.

`````

`````{tab} Superiore

Siano $C_{\text{ora}}$ il prezzo orario di una replica, $\nu^\ast$ il numero di
token generati al secondo che la replica sostiene rispettando le promesse (la
capacità $\mu^\ast$ moltiplicata per il numero medio di token per risposta) e
$\bar\rho$ l'utilizzazione media, definita come il rapporto fra i token serviti
e quelli che le repliche accese avrebbero potuto servire. Il costo per token
generato è

$$
c = \frac{C_{\text{ora}}}{3600\,\nu^\ast\,\bar\rho}.
$$

Con $C_{\text{ora}} = 2$ € (un valore d'esempio) e $\nu^\ast = 2560$ token/s
(64 sequenze a 40 token/s), per $\bar\rho = 1$ si ha $c = 2/(3600 \cdot 2560)
\approx 2{,}2 \cdot 10^{-7}$ €, circa 0,22 € per milione di token; per
$\bar\rho = 0{,}36$ si arriva a circa 0,60 €. [Il fattore $1/\bar\rho$ dice per
quanto la capacità in eccesso moltiplica il costo]{.pt-matita}, e riassume in
un solo numero tutte le scelte precedenti: il margine $1 - \rho^\ast$, la
riserva per il ritardo d'avvio, la finestra che rallenta la discesa, la replica
calda preferita allo *scale to zero*.

La formula attribuisce l'ora intera ai soli token generati. Per ripartirla anche
sui token letti nel prefill serve una regola, e quella naturale pesa ciascuna
fase per il tempo di scheda che occupa, tenendo conto che il prefill è
compute-bound e si raccoglie in batch di migliaia di token, mentre il decode è
memory-bound. I listini, del resto, applicano di solito prezzi diversi ai token
in ingresso e a quelli in uscita, e scontano i token d'ingresso trovati nella
cache del prefisso.

Con le istanze **prerilasciabili** (*spot*, *preemptible*) il fornitore vende la
propria capacità inutilizzata con uno sconto $d$, e può revocarle con un
preavviso $T_{\text{preavviso}}$ di secondi o minuti. Nell'addestramento il
rimedio contro la revoca è il checkpoint periodico. Nel serving, invece, lo
stato che si perde è la KV cache delle richieste in volo: per ricostruirla
bisogna rifare il prefill, con un costo proporzionale al contesto accumulato, e
chi aspettava subisce di nuovo il TTFT. Se $\omega$ è la frazione di lavoro
perso o rifatto, il costo effettivo è

$$
c_{\text{spot}} = \frac{1-d}{1-\omega}\,c,
$$

che è conveniente finché $1 - d < 1 - \omega$, cioè finché lo sconto supera la
quota di lavoro perso. Nel lavoro perso rientra anche l'avvio a freddo della
replica che prende il posto di quella revocata.

SpotServe {cite}`miao2024spotserve` riduce $\omega$ in tre modi. Riadatta la
configurazione di parallelismo al numero di istanze disponibili; pianifica la
migrazione come un accoppiamento bipartito (con l'algoritmo di Kuhn e Munkres)
che minimizza i dati da spostare; e usa il preavviso per registrare a grana fine
l'avanzamento di ogni richiesta, in modo che dopo la revoca la si possa
riprendere dal punto in cui era arrivata. Nelle misure degli autori, condotte su
tracce reali di revoche, il costo scende del 54% rispetto all'uso delle sole
istanze normali.

Un servizio su istanze prerilasciabili si organizza quindi su due strati: una
base di istanze normali, dimensionata sul minimo del traffico e sulla quota che
non tollera interruzioni, e la parte variabile su istanze prerilasciabili.

`````

## Quanto della scheda si usa davvero

Il costo per token dice quanto si paga, ma non quanto la scheda potrebbe dare
ancora: per saperlo si confronta il lavoro che svolge con il massimo che
potrebbe svolgere. Nell'addestramento la misura di riferimento è l'utilizzazione
dei FLOP del modello (MFU), la quota dei calcoli possibili che la scheda sta
effettivamente eseguendo. Applicata alla generazione parola per parola, il
decode, questa misura dà un numero molto basso, il 4% per il modello d'esempio.
[In questo caso, però, basso non significa sprecato]{.pt-matita}.

`````{tab} Elementare

Un furgone ha due limiti, ma sulla fiancata c'è scritto solo il primo: quanti
chili può portare. Il secondo è lo spazio che c'è dentro. Se lo si carica di
mattoni, si raggiunge il peso massimo molto prima di riempire lo spazio; se lo
si carica di cuscini di piume, lo spazio è pieno quando la bilancia segna un
ventesimo della portata. Un ispettore che giudicasse dal peso il furgone dei
cuscini lo troverebbe sfruttato al 5% e scriverebbe «spreco». Avrebbe torto,
perché nel furgone non entra un cuscino in più.

Una scheda ha gli stessi due limiti, i due tetti già incontrati a proposito
della {doc}`memoria della GPU </GPU/gerarchia-memoria>`. I chili sono i calcoli
che la scheda sa eseguire in un secondo; lo spazio è la quantità di numeri che
riesce a ricevere dalla memoria in un secondo. Addestrare un modello, o leggere
un prompt lungo, è un carico di mattoni: si fanno molti calcoli per ogni numero
trasportato, e il limite è il peso. Generare una parola alla volta è un carico
di piume: per ogni parola si rilegge tutto il modello e si fanno pochissimi
calcoli su ciò che si è letto, e il limite è lo spazio.

Per questo un servizio si giudica con due misure, una per ciascun limite. La
prima dice quale quota dei calcoli possibili si sta eseguendo, la seconda quale
quota della velocità della memoria si sta usando. Quando si genera una parola
alla volta, la prima misura è quasi sempre bassa: per un modello di medie
dimensioni che scrive per sessantaquattro persone insieme, si aggira sul 4%.
Questo valore non segnala nessun difetto; quanto resta da guadagnare lo dice la
seconda misura.

Una strada per guadagnare è comprimere le piume, scrivendo i numeri del modello
con meno cifre: il carico è sempre lo stesso modello, ma occupa meno spazio, e
ogni viaggio, cioè ogni parola generata, dura meno.

L'altra strada sembrerebbe quella di caricare più richieste nello stesso
viaggio, ma funziona solo in parte. Il modello, riletto una volta, serve a
tutte le richieste, e quella parte del carico diventa più densa. Ogni
richiesta, però, porta con sé i propri appunti, che vanno riletti anch'essi a
ogni parola: sono altri cuscini, che occupano spazio e non pesano. Con
conversazioni lunghe gli appunti diventano la parte maggiore del carico, e il
furgone resta pieno di piume comunque lo si carichi. Per questo, nella
generazione, conta quasi sempre la seconda misura, e con conversazioni lunghe
si guadagna soprattutto rendendo più corti gli appunti.

`````

`````{tab} Superiore

L'MFU (*model FLOPs utilization*), introdotta per l'addestramento
{cite}`chowdhery2023palm` e già incontrata nel
{doc}`parallelismo distribuito </GPU/parallelismo-distribuito>`, è il rapporto
fra i FLOP al secondo richiesti dal modello e il picco di calcolo della scheda.
In inferenza una passata richiede circa $2N_p$ FLOP per token, quindi a $\nu$
token al secondo si ha

$$
\text{MFU} = \frac{2 N_p\, \nu}{P_{\text{picco}}},
$$

dove $P_{\text{picco}}$ è il picco di calcolo in FLOP/s, lo stesso simbolo usato
per il roofline in {doc}`La memoria </GPU/gerarchia-memoria>`. Per
$N_p = 8\cdot10^9$ parametri, $\nu = 2560$ token/s (64 sequenze a 40 token/s) e
una scheda da $P_{\text{picco}} = 10^{15}$ FLOP/s densi in 16 bit si ottiene
$\text{MFU} = 2 \cdot 8\cdot10^9 \cdot 2560 / 10^{15} \approx 4{,}1\%$. Il
decode si trova sotto il ginocchio del roofline, e il vincolo è la banda.
L'indice pertinente è l’**utilizzazione di banda del modello** (MBU, *model
bandwidth utilization*) {cite}`agarwal2023inference`, il rapporto fra i byte che
ogni passo deve leggere, moltiplicati per i passi al secondo, e la banda di
picco:

$$
\text{MBU} = \frac{(M_w + M_{\text{kv}})/\text{TPOT}}{B_{\text{picco}}},
$$

dove $M_w$ sono i byte dei pesi, letti una volta per passo qualunque sia la
dimensione del batch, e $M_{\text{kv}}$ i byte della KV cache di tutte le
sequenze del batch. Con i pesi in bf16, $M_w = 16$ GB, e un TPOT di 25 ms, i
soli pesi richiedono $16/0{,}025 = 640$ GB/s, pari al 21% di $B_{\text{picco}}
= 3$ TB/s. La KV cache aggiunge la sua parte, che con 64 sequenze e duemila
token di contesto (a 128 KiB per token) vale altri 17 GB, poco più dei pesi. In
tutto l'MBU arriva quindi a circa il 44%. Un'MBU lontana dal 100% nel decode
dice quanto resta da guadagnare, e indica passi che non saturano la banda:
kernel troppo piccoli, tempi di lancio non coperti, sincronizzazioni fra
schede.

Gli interventi possibili si leggono sul roofline, e il batching ha un limite che
si vede solo contando anche la cache. In un passo con $b$ sequenze di contesto
$n_{\text{ctx}}$ si eseguono circa $2N_p b$ FLOP e si leggono
$M_w + b\,n_{\text{ctx}}\,m_{\text{kv}}$ byte, dove $m_{\text{kv}}$ sono i byte
di cache per token, quindi l'intensità aritmetica vale

$$
I(b) = \frac{2N_p\, b}{M_w + b\,n_{\text{ctx}}\,m_{\text{kv}}}
\;\xrightarrow{\;b\to\infty\;}\; \frac{2N_p}{n_{\text{ctx}}\,m_{\text{kv}}}.
$$

Il batching ammortizza dunque i pesi, ma non la cache, che ogni sequenza porta
con sé. Con $m_{\text{kv}} = 128$ KiB (GQA a otto teste di chiavi e valori) e
$n_{\text{ctx}} = 2000$ il limite vale
$1{,}6\cdot10^{10}/(2000 \cdot 131\,072) \approx 61$ FLOP/byte, contro un
ginocchio a $P_{\text{picco}}/B_{\text{picco}} \approx 333$. Di conseguenza
nessuna dimensione del batch porta il decode oltre il ginocchio, e l'MFU resta
sotto $61/333 \approx 18\%$; il ginocchio si raggiunge solo con contesti
inferiori a circa trecentosettanta token.

Nel decode, quindi, l'indice pertinente resta quasi sempre l'MBU, e gli
interventi utili sono quelli che riducono i byte da leggere: la quantizzazione
dei pesi, che aumenta il throughput a MBU costante, e le tecniche che riducono
la cache (GQA, MLA, cache quantizzata). L'MFU torna a essere l'indice giusto nel
prefill di centinaia di token o più. Conta i soli FLOP del modello: una
ricomputazione (di attivazioni scartate, o di una KV cache persa) consuma
potenza di calcolo senza entrare nel numeratore, ed è giusto così, perché è
lavoro che non produce token.

`````

Capacità, metrica, tempo di avvio e costo dipendono gli uni dagli altri, e per
questo le scelte che li riguardano vanno prese insieme. La capacità, misurata
con un carico che arriva al proprio ritmo come quello reale, stabilisce quanto
traffico serve una replica. La metrica dell'autoscaler e il tempo di avvio
stabiliscono quanta capacità in eccesso bisogna pagare per rispettare le
promesse. Il costo per token, infine, è l'effetto di queste due scelte, diviso
per quanto bene la scheda viene sfruttata all'interno di ogni passo.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
-  La capacità di una replica si misura facendo arrivare clienti finti a un
  ritmo fissato, come quelli veri, e aumentando il ritmo finché le promesse non
  vengono più rispettate. Dieci amici che tornano in fila solo dopo essere stati
  serviti rallentano insieme al panettiere, e con loro la fila lunga non si
  forma mai.
-  Per decidere quante repliche accendere non si guarda quanto lavora la scheda,
  che con il continuous batching segna il pieno anche con una richiesta sola. Si
  guardano la fila e le richieste aperte, che svolgono il ruolo della frequenza
  nella rete elettrica. La regola è proporzionale: si aggiungono repliche
  subito, se ne tolgono piano, e si contano quelle già in arrivo.
-  Una replica nuova è pronta dopo un avvio a freddo. Se i pesi arrivano da un
  archivio in rete, quasi tutto quel tempo se ne va nel portarli nella scheda,
  e servono minuti; se sono già vicini, il trasferimento dura pochi secondi.
  Durante l'avvio il traffico continua a salire, e la riserva necessaria è la
  rampa moltiplicata per il ritardo. Nessuna riserva ragionevole copre un salto
  improvviso: un avvio cortissimo, come quello di Dinorwig, lo lascia scoperto
  solo per la durata dell'avvio, e lo copre del tutto soltanto un calendario
  che permette di vederlo arrivare.
-  Nella giornata simulata, inseguire il traffico dimezza le ore pagate rispetto
  a tenere accese le repliche del picco. Otto minuti di avvio lasciano otto
  minuti scoperti; tre repliche di scorta aggiungono 72 ore e non li eliminano,
  mentre il calendario li elimina quasi senza costi aggiuntivi.
-  Il costo di un token è il prezzo dell'ora diviso per i token serviti in
  quell'ora: le ore pagate mentre le repliche restano ferme lo moltiplicano,
  come succede alle centrali di punta. Le schede prerilasciabili costano meno e
  possono essere ritirate con poco preavviso; convengono se lo sconto supera il
  lavoro da rifare, e sempre sopra una base di schede normali.
-  Nella generazione parola per parola la quota dei calcoli usati è quasi
   sempre bassa, e bassa non significa sprecata: il furgone è pieno di piume.
   Quanto resta da guadagnare lo dice la quota della velocità della memoria che
   si sta usando.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
-  La capacità $\mu^\ast$ è il massimo tasso d'arrivo per cui la conformità
  resta sopra la quota dichiarata, e si misura con un generatore a ciclo aperto
  su un campione del traffico reale. Il ciclo chiuso obbedisce a
  $\lambda = N_u/(W + T_{\text{pausa}})$, si adegua al server e omette le
  richieste che avrebbero trovato la coda {cite}`schroeder2006open`; è corretto
  solo per popolazioni fisse.
-  L'autoscaler è un controllo proporzionale, $N_r' = \lceil N_r \cdot
   \text{metrica}/\text{bersaglio} \rceil$, con una tolleranza e un'isteresi
   asimmetrica (in Kubernetes sale subito e scende solo fino al massimo delle
   raccomandazioni degli ultimi 300 s). La metrica `utilization.gpu` satura con
   il continuous batching; la metrica giusta è la concorrenza per replica, $L_r
   = \lambda W/N_r$, oppure la coda $L_q$, stabile se e solo se $\lambda <
   N_r\mu$. Le repliche in avvio vanno contate.
-  Quando i pesi arrivano dalla rete, $T_{\text{avvio}}$ è dominato da
   $M_w/B_{\text{canale}}$ (140 GB: 140 s a 1 GB/s, 2,8 s dalla memoria
   dell'host), e ServerlessLLM sfrutta la gerarchia dei canali
   {cite}`fu2024serverlessllm`; con i pesi vicini contano anche il
   riscaldamento e l'attesa della macchina. Una rampa richiede una riserva
   $\lceil \dot\lambda_{\max} T_{\text{avvio}} / (\rho^\ast\mu^\ast)\rceil$, un
   gradino $\Delta\lambda$ una riserva grande quanto il salto. Senza quella
   riserva la scopertura dura quanto l'avvio: accorciarlo la riduce, e solo la
   previsione la annulla. Lo *scale to zero* elimina il costo dei periodi vuoti
   al prezzo di aggiungere $T_{\text{avvio}}$ al primo TTFT.
-  Il costo per token generato è $c = C_{\text{ora}}/(3600\,\nu^\ast\bar\rho)$:
   la capacità in eccesso entra come fattore $1/\bar\rho$, e le repliche si
   pagano anche mentre si avviano. Le istanze prerilasciabili convengono finché
   lo sconto $d$ supera la quota di lavoro da rifare $\omega$; SpotServe riduce
   $\omega$ riadattando il parallelismo, migrando a costo minimo e riprendendo
   ogni richiesta dal punto raggiunto {cite}`miao2024spotserve`.
-  Nel decode l'MFU $= 2N_p\nu/P_{\text{picco}}$ {cite}`chowdhery2023palm` è
   bassa (4% nell'esempio), e con contesti lunghi il batching non porta
   l'intensità aritmetica al ginocchio, perché ammortizza i pesi ma non la
   cache: l'intensità tende a $2N_p/(n_{\text{ctx}} m_{\text{kv}})$. L'indice
   pertinente è l'MBU, $(M_w + M_{\text{kv}})/(\text{TPOT}\cdot
   B_{\text{picco}})$ {cite}`agarwal2023inference`, e gli interventi utili sono
   quelli che riducono i byte da leggere.
```
`````

Il calcolo delle repliche presuppone che, una volta accese, funzionino. In
produzione, però, questo non è garantito: un fornitore rallenta, una replica si
guasta a metà di una risposta, un cliente invia in un
minuto il traffico di un'ora. Che cosa si mette fra le applicazioni e i modelli
per resistere a questi guasti è l'argomento di
{doc}`Davanti ai modelli </MLOps/gateway-e-affidabilita>`.
