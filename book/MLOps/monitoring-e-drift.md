---
titolo_ricerca: "Monitoraggio e data drift: sorvegliare un modello"
descrizione: "Come si controlla un modello in produzione, quali metriche
  guardare, come si rileva il data drift e come si rilascia senza rompere
  nulla."
---
# Sorvegliare un modello vivo

La sezione {doc}`Quando i dati cambiano </MachineLearning/dati-che-cambiano>`
aveva proposto un'immagine: un modello in funzione, che risponde a persone
vere, va trattato «come un impianto, non come un quadro appeso». Un quadro, una
volta appeso, non richiede più alcuna cura; un impianto invece lavora, consuma,
si scalda, perde la taratura, e va sorvegliato da una sala di controllo piena di
spie e di manometri. In quella sezione l'immagine serviva a spiegare *perché* un
modello va monitorato. Restava da stabilire come farlo: quali strumenti
installare sull'impianto, dove mettere le spie, a quale soglia farle accendere e
che cosa fare quando una si accende. È il lato operativo di un problema che là
era stato posto in termini statistici.

Fra un modello e un impianto industriale c'è però una differenza: il modello,
quando si guasta, non fa rumore. Una pompa che si rompe fischia, perde liquido,
si ferma. Un modello che ha smesso di rappresentare bene il mondo continua
invece a rispondere con la prontezza di sempre, e nessun messaggio di errore
segnala che le sue risposte stanno diventando, poco alla volta, sbagliate. Il
monitoraggio sostituisce il fischio che manca.

## Che cosa si misura

Prima di tutto bisogna stabilire che cosa misurare. Le grandezze da sorvegliare
si dispongono su tre livelli, dal più facile e immediato da leggere al più
prezioso e lento da ottenere. I livelli vanno tenuti distinti, perché ciascuno
risponde a una domanda diversa e fornisce la risposta in tempi diversi.

`````{tab} Elementare

Il cruscotto di un’auto ha tre quadranti, e ciascuno ti dice una cosa diversa.

Il primo quadrante raccoglie le spie di base: motore acceso, temperatura,
livello della benzina. Ti dicono se la macchina *funziona come macchina*, cioè
se si accende, non fuma e risponde all'acceleratore. Per un modello le domande
corrispondenti sono queste: il servizio è attivo? Risponde in fretta? Ogni tanto
va in errore? Le spie di base si accendono in un istante, e per farlo non hanno
bisogno di sapere niente di *dove* stai andando. La rapidità del servizio,
però, non si giudica sulla media. Una macchina che parte al primo colpo
novantanove volte su cento, e alla centesima ti lascia fermo in mezzo
all'incrocio, in media parte benissimo; eppure la media nasconde proprio la
volta in cui resti fermo.

Il secondo quadrante ti dice come stai guidando *adesso*: che tipo di strada
stai percorrendo, quante curve ci sono, a che velocità vai. Per un modello vuol
dire sapere che tipo di richieste gli stanno arrivando e che tipo di risposte
sta dando. Se ieri riceveva email lunghe in media 80 parole e oggi ne riceve da
200, o se ieri segnalava come spam il 20% dei messaggi e oggi il 45%, il
quadrante te lo mostra subito, anche se non sai ancora se il cambiamento sia un
bene o un male.

Il terzo quadrante è il più importante e anche il più lento, perché risponde
alla domanda *sei arrivato dove volevi?* Lo scopri solo alla fine del viaggio,
confrontando il punto in cui ti trovi con la meta. Per un modello è la qualità
vera delle risposte: aveva ragione? Per saperlo serve la risposta giusta
(l'utente ha cliccato, il paziente era malato), che spesso arriva con giorni o
settimane di ritardo, e a volte non arriva mai.

Il secondo quadrante cambia mentre sei ancora in strada e puoi accostare; il
terzo parla soltanto a viaggio finito. Per questo le spie di mezzo contano più
di quanto sembri: [sono le sole che avvisano di un possibile problema di
qualità quando puoi ancora intervenire]{.pt-matita}.

`````

`````{tab} Superiore

Ai tre livelli corrispondono tre famiglie di metriche, che differiscono per
natura e soprattutto per latenza: le prime due si calcolano sul traffico così
com'è, la terza richiede le etichette vere.

1. **Metriche di sistema** (salute del servizio). Sono le stesse che si usano
   per i sistemi distribuiti: la latenza (misurata di norma attraverso i
   percentili, $p_{50}$ e soprattutto $p_{99}$, e non attraverso la media, che
   nasconde le code lente), il tasso di errore (risposte 5xx, eccezioni,
   timeout), il throughput e l'uptime. Non dicono nulla sulla *correttezza*
   delle predizioni, ma sono disponibili in tempo reale e misurano la parte del
   servizio che si rompe per prima.

2. **Proprietà statistiche di input e output**. Si sorvegliano le distribuzioni
   delle *feature* in ingresso e delle predizioni in uscita: media, varianza,
   quantili e frazione di valori mancanti per ogni *feature*. Per un
   classificatore si sorveglia anche il tasso di ciascuna classe predetta, cioè
   la frazione di richieste a cui il modello assegna una data classe,
   $\hat{p}_c = \frac{1}{N}\sum_{i=1}^{N}\mathbb{1}[\hat{y}_i = c]$, dove $N$ è
   il numero di richieste nella finestra e $\hat{y}_i$ la classe predetta per
   la $i$-esima. Queste metriche non richiedono le etichette vere, e sono
   l’**allarme anticipato** del drift.

3. **Qualità vera** (metriche di modello: accuratezza, F1, calibrazione, errore
   di regressione). È la grandezza che interessa davvero, ma richiede le
   etichette vere, e qui nasce il problema strutturale del **ritardo delle
   etichette** (*label delay*) {cite}`huyen2022designing`: l'etichetta arriva
   in ritardo (se un prestito verrà rimborsato si scopre dopo mesi, una
   diagnosi viene confermata dopo settimane) oppure non arriva affatto. La
   qualità vera è quindi una metrica *ritardata*, e per questo i proxy
   statistici del livello 2 diventano necessari: [sono l'unica spia che può
   accendersi *prima* che il danno sia misurabile]{.pt-matita}. Restano però
   spenti davanti a un *concept shift* puro.

`````

I livelli due e tre riprendono, resi più precisi, i controlli già abbozzati in
{doc}`Quando i dati cambiano </MachineLearning/dati-che-cambiano>`: che cosa
entra, che cosa esce, quanto si sbaglia. Il livello uno è invece nuovo, ed è il
più ordinario e il più spesso dimenticato. Un modello può produrre predizioni
perfette e restare inutile: ad esempio perché risponde in tre secondi quando
l'utente ne aspetta uno, o perché va in errore su un input malformato che
nessuno aveva previsto.

## Rilevare il drift in pratica

Il secondo livello, che sorveglia il tipo di richieste in arrivo e di risposte
in uscita, è quello in cui si rileva la deriva (in inglese *drift*). La sezione
«Quando i dati cambiano» ha già classificato i modi in cui il mondo può
allontanarsi da com'era durante l'addestramento {cite}`quinonero2009dataset`;
ne richiamiamo i tre nomi, ciascuno con la sua definizione.

Si ha un covariate shift quando cambia il *tipo di richieste che arrivano*,
perché al servizio si rivolge altra gente, con altre caratteristiche. Si ha un
label shift quando cambiano le *proporzioni delle risposte giuste*: le frodi,
ad esempio, erano una su cento e adesso sono una su dieci. Il concept shift è il
più insidioso. Le richieste sembrano identiche, ma è cambiata *la regola* che
lega la richiesta alla risposta giusta: il modello continua a rispondere come
ha imparato, mentre la risposta corretta è diventata un'altra.

Sul piano operativo, la domanda è come ci si *accorge*, mentre accade, che uno
di questi cambiamenti è in corso.

Lo strumento è già noto: un classificatore addestrato a distinguere i dati di
ieri da quelli di oggi. Il suo nome è *test a due campioni con classificatore*
(*classifier two-sample test*), e in «Quando i dati cambiano» lo abbiamo
chiamato, più brevemente, il detective. Quanto bene ci riesce si misura con
l’AUC, incontrata parlando di {doc}`metriche </MachineLearning/metriche>`. In
questo uso l’AUC vale $1$ quando il detective indovina sempre da quale dei due
periodi viene un dato, e $0{,}5$ quando tira a indovinare, perché scegliendo a
caso fra un dato di ieri e uno di oggi si indovina una volta su due.

Un'AUC vicina a $0{,}5$ dice quindi che i due periodi sono indistinguibili *per
il detective*, e questa è una rassicurazione, non una prova. Il motivo è che le
colonne dei dati (nel gergo le *feature*, il nome che portano anche nel codice)
possono essere decine. Se uno spostamento piccolo ne tocca soltanto una o due,
il detective non lo distingue dalle differenze che il caso produce comunque fra
due settimane qualsiasi, e l'AUC resta ferma. Se invece uno spostamento
altrettanto piccolo tocca molte colonne insieme, il detective lo trova, anche
quando ciascuna colonna, presa da sola, si è mossa di pochissimo: un
classificatore mette insieme gli indizi che vengono da tutte le colonne, e
molti indizi piccoli, sommati, diventano un segnale.

In quella sezione il detective serviva per una diagnosi fatta una volta
sola. Su un modello in servizio diventa invece una sorveglianza continua,
e questo obbliga a prendere tre decisioni. La prima riguarda che cosa
confrontare: si sceglie un periodo in cui il modello funzionava bene, la
*finestra di riferimento*, che resta ferma, e lo si confronta con il periodo
appena trascorso, la *finestra corrente*, che invece avanza giorno dopo giorno.
La seconda è la soglia, cioè il valore dell'AUC oltre il quale far scattare
l'allarme. La terza è la localizzazione: capire quale colonna dei dati è
cambiata, perché sapere soltanto che qualcosa è cambiato non dice a nessuno che
cosa fare.

`````{tab} Elementare

Il detective funziona come il metal detector dell'aeroporto: non deve sapere
*che cosa* porti in valigia, gli basta accorgersi che qualcosa è diverso dal
solito e far scattare un bip.

Prima, però, bisogna decidere che cosa sia «il solito» e con che cosa
confrontarlo. Da una parte si tiene ferma una settimana in cui non è successo
niente: è il termine di paragone. Dall'altra ci sono i passeggeri che stanno
passando adesso, e qui si decide quanto indietro guardare. Se guardi solo gli
ultimi dieci passeggeri, basta una comitiva di sciatori con gli scarponi perché
sembri cambiato il mondo; se guardi l'ultimo mese, quando l'allarme suona chi
doveva passare è già passato.

Poi il metal detector va tarato con giudizio. Se è troppo sensibile suona per la
fibbia della cintura di tutti, e dopo il decimo falso allarme le guardie
smettono di dargli retta: è il modo peggiore di fallire, perché da quel momento
ignorano anche l'allarme vero. Se è troppo poco sensibile, lascia passare il
coltello. Tararlo bene vuol dire scegliere la soglia giusta fra questi due
estremi. Quando suona, serve una seconda ispezione che dica *dove* è cambiato
qualcosa (quale tasca, quale *feature*), perché il bip da solo non basta a
decidere che cosa fare.

`````

`````{tab} Superiore

In notazione, le tre famiglie sono il *covariate shift* ($P(\mathbf{x})$
cambia, mentre $P(y \mid \mathbf{x})$ resta invariata), il *label shift*
($P(y)$ cambia, mentre $P(\mathbf{x} \mid y)$ resta invariata) e il *concept
shift* (cambia $P(y \mid \mathbf{x})$). Le tre decisioni operative sono le
seguenti.

- **Finestre temporali**. Si fissa una **finestra di riferimento**, cioè un
  periodo in cui il modello funzionava correttamente (spesso i dati di
  addestramento, o un mese «buono»), e la si confronta con una **finestra
  corrente** che scorre nel tempo: le ultime $n$ richieste, oppure le richieste
  dell'ultimo giorno. Le finestre corte reagiscono in fretta ma sono rumorose;
  quelle lunghe sono stabili ma lente.
- **Soglia sull'indicatore**. L'AUC del detective va da circa $0{,}5$ (finestre
  che quel classificatore non distingue) a $1$ (finestre perfettamente
  separabili). In assenza di qualunque shift, per effetto del rumore
  campionario, oscilla attorno a $0{,}5$, anche al di sotto. Per un punteggio
  fissato, la deviazione standard dell'AUC sotto l'ipotesi nulla è quella della
  statistica di Mann–Whitney, $\sqrt{(n_1+n_2+1)/(12\,n_1 n_2)}$, che per due
  finestre di duemila record vale $0{,}009$. Per un classificatore addestrato e
  valutato in validazione incrociata la dispersione è maggiore, e la
  distribuzione nulla si stima per permutazione, rimescolando le etichette
  «ieri» e «oggi». Una soglia come $0{,}65$ sta comunque molto oltre questa
  oscillazione. Non la si calibra quindi sui falsi allarmi dovuti al rumore
  campionario, che a quella distanza non si presentano, ma sull'errore
  opposto, cioè su quanto scostamento si è disposti a lasciar passare senza
  accorgersene.
- **Test per singola *feature***. Il detective è un test *multivariato*: dice
  *se* qualcosa è cambiato, non *che cosa*. Per localizzare il cambiamento gli
  si affianca un test *univariato*, eseguito colonna per colonna. Di solito si
  usa il test di **Kolmogorov–Smirnov** a due campioni, la cui statistica è la
  massima distanza verticale fra le due funzioni di ripartizione empiriche,

  $$
  D = \sup_x \left| F_{\text{rif}}(x) - F_{\text{cur}}(x) \right|,
  $$

  dove $F_{\text{rif}}$ e $F_{\text{cur}}$ sono le CDF empiriche della
  *feature* nella finestra di riferimento e in quella corrente. Il test
  presuppone osservazioni indipendenti all'interno di ciascuna finestra e una
  variabile continua. Con serie autocorrelate, come sono quasi sempre i dati di
  un servizio, il $p$-value è troppo piccolo; con valori ripetuti (interi,
  colonne discrete) il test diventa conservativo. In entrambi i casi l'ampiezza
  $D$ resta comunque interpretabile. Un test univariato, inoltre, per
  costruzione non vede i cambiamenti nella dipendenza fra le colonne.
  Un'alternativa diffusa, basata sugli istogrammi, è il *Population Stability
  Index*.

  Sul versante multivariato il detective è il *classifier two-sample test* di
  {cite}`lopezpaz2017revisiting`, e ha un concorrente che non richiede
  addestramento, la **maximum mean discrepancy** {cite}`gretton2012kernel`.
  Dato un nucleo $k$ (per esempio gaussiano), si definisce
  $\mathrm{MMD}^2 = \mathbb{E}[k(\mathbf{x},\mathbf{x}')] +
  \mathbb{E}[k(\mathbf{z},\mathbf{z}')] -
  2\,\mathbb{E}[k(\mathbf{x},\mathbf{z})]$, con $\mathbf{x},\mathbf{x}'$
  estratti in modo indipendente dalla finestra di riferimento e
  $\mathbf{z},\mathbf{z}'$ da quella corrente (vettori di feature, non
  etichette). Con un nucleo caratteristico la MMD vale zero se e solo se le due
  distribuzioni coincidono. La stima richiede $O(n^2)$ valutazioni del nucleo,
  la soglia si ottiene per permutazione, e la larghezza del nucleo svolge il
  ruolo che nel detective ha il classificatore.

  Il confronto sistematico di queste procedure (riduzione di dimensione seguita
  da test univariati con correzione, oppure da un classificatore) si deve a
  Rabanser, Günnemann e Lipton {cite}`rabanser2019failing`. Nelle loro prove i
  test KS con correzione di Bonferroni, applicati alle uscite di un
  classificatore già addestrato, danno i risultati migliori; il classificatore
  che distingue le finestre, invece, è debole con un centinaio di campioni o
  meno, e recupera quando i campioni crescono.

  Sul criterio di allarme, la scelta istintiva è suonare quando il test rifiuta
  l'ipotesi nulla, ed è sbagliata. Con le numerosità tipiche di una finestra di
  produzione (migliaia di record) il KS ha una potenza enorme. Uno spostamento
  di due decimi di deviazione standard, che su una feature poco influente il
  modello quasi non avverte, con $n = 2000$ per finestra dà tipicamente $p \sim
  10^{-7}$, e il test rifiuta l'ipotesi nulla quasi a ogni finestra. La
  correzione di Bonferroni non risolve il problema, perché risponde a un'altra
  difficoltà: protegge dai rifiuti *falsi* dovuti alla molteplicità dei test,
  mentre qui i rifiuti sono veri. Davanti a scostamenti come questo, del resto,
  i $p$-value stanno ordini di grandezza sotto le soglie che si usano, anche
  corrette per decine o centinaia di colonne. L'allarme va quindi fondato
  sull'ampiezza dello scostamento ($D$, oppure una distanza normalizzata,
  oppure il PSI), con una soglia decisa in base al significato pratico; il
  $p$-value serve al più come filtro contro il rumore delle finestre piccole.

  Il **PSI** (*Population Stability Index*), lo standard di fatto nel settore
  del credito, è una di queste ampiezze. Si dividono i valori in fasce (di
  solito i decili della finestra di riferimento) e si calcola, sommando fascia
  per fascia,

  $$
  \mathrm{PSI} \;=\; \sum_i \,(q_i - r_i)\,\log\frac{q_i}{r_i},
  $$

  dove $r_i$ e $q_i$ sono le quote di riferimento e correnti nella fascia $i$.
  Si tratta della divergenza di Kullback–Leibler simmetrizzata fra le due
  ripartizioni, $\mathrm{KL}(q\,\|\,r) + \mathrm{KL}(r\,\|\,q)$. Nella pratica
  la si legge con soglie convenzionali (sotto $0{,}1$ quiete, oltre $0{,}25$
  deriva da esaminare), che sono una regola empirica del credito e non il
  risultato di un calcolo. Il PSI, inoltre, dipende dalla numerosità dei
  campioni. Con $B$ fasce fissate e due finestre di $n_r$ e $n_c$ record
  estratte dalla stessa distribuzione, $\mathrm{PSI}/(1/n_r + 1/n_c)$ si
  distribuisce approssimativamente come un $\chi^2$ con $B-1$ gradi di libertà.
  Ne segue che il PSI vale in media $(B-1)(1/n_r + 1/n_c)$ anche quando non è
  cambiato niente {cite}`yurdakul2020statistical`: con dieci fasce e duecento
  record per finestra il valore medio è $0{,}09$, già a ridosso della soglia di
  quiete. Gli stessi autori mostrano che con la soglia $0{,}1$ i falsi allarmi
  sono troppi finché le due finestre non superano qualche centinaio di record
  ciascuna, e che la potenza delle due soglie cala al crescere della
  numerosità. La soglia va quindi fissata in base alla numerosità delle
  finestre e al numero di fasce, e non copiata dalla regola empirica: un
  quantile di quella distribuzione dà il minimo sotto il quale il PSI non si
  distingue dal caso, e sopra quel minimo decide il significato pratico.

  Una fascia vuota in una delle due finestre manda il logaritmo all'infinito;
  per questo le implementazioni fondono le fasce troppo povere di dati, oppure
  aggiungono a ciascuna una quota minima prima di dividere. Il PSI copre anche
  il caso a cui il KS non si applica, quello delle colonne categoriche, dove una
  categoria assente in una delle due finestre è la norma e non l'eccezione. Lì
  la stessa somma si calcola con le categorie al posto delle fasce, oppure si
  usa un test chi-quadro sulle frequenze, con la stessa avvertenza già fatta per
  il KS sull'eccesso di potenza.

`````

La deriva ha una particolarità: in un'istantanea non si vede. Il grafico dei
valori di oggi, preso da solo, non appare né normale né anomalo, e diventa
l'uno o l'altro soltanto accanto a quello di prima. La {numref}`fig-deriva-ks`
mostra sei mesi di una stessa colonna: la finestra di riferimento resta ferma,
mentre quella corrente se ne allontana mese dopo mese.

Le due curve della figura non rappresentano i valori grezzi, ma la loro
**cumulata**: in ogni punto dell'asse orizzontale la curva indica quale
frazione dei dati sta sotto quel valore. Parte da zero a sinistra, arriva a uno
a destra, e se i dati si spostano verso destra la curva si sposta con loro. La
misura della deriva è allora la più semplice possibile: la distanza fra le due
curve nel punto in cui sono più lontane, che nella figura è il segmento
verticale. Questa distanza si chiama $D$, e il test che la calcola porta il
nome dei due matematici che l'hanno costruito, Kolmogorov per la versione a un
campione e Smirnov per quella a due campioni che serve qui: in sigla, **KS**.

```{figure} ../figures/deriva-ks.svg
:name: fig-deriva-ks
:alt: "Una curva cumulativa teal sta ferma; una curva terracotta, che all'inizio le sta sopra esattamente, scivola verso destra mese dopo mese. Un segmento verticale ocra unisce le due curve nel punto in cui sono più distanti, e la scritta sotto dice di quanto: si parte da zero e si arriva a 0,40, ben oltre la soglia di 0,10."
:width: 92%

Le due finestre in cumulata, mese per mese. Il segmento verticale è la
statistica $D$, cioè il punto in cui le due curve si allontanano di più. Il
valore di $D$ decide se suonare l'allarme, e
cresce da un mese all'altro: $0$ al mese zero, $0{,}06$ al mese 1, e poi
$0{,}12$, $0{,}20$, $0{,}29$, $0{,}40$.
```

La figura mostra due cose che il numero $D$, da solo, non direbbe. La prima è
*dove* cade il segmento. Non cade ai bordi, perché lì le due curve coincidono
comunque (a sinistra valgono entrambe zero, a destra entrambe uno), ma nel
mezzo. Quando una distribuzione simmetrica e con un solo picco si sposta senza
cambiare forma, come in questa figura, il segmento cade esattamente a metà
strada fra il centro di ieri e il centro di oggi; con una forma asimmetrica, o
con una larghezza che cambia, il punto si sposta altrove. La seconda è che la
soglia disegnata, quello $0{,}10$, è una soglia sull'ampiezza del segmento,
stabilita in base a quanto si è disposti a lasciar spostare i dati prima di
preoccuparsi.

Il test KS restituisce però anche un secondo numero, e usarlo come soglia è un
errore comune.

`````{tab} Elementare

Il secondo numero, accanto a $D$, è il $p$-value, che dice quanto sarebbe
improbabile osservare uno scarto così grande se in realtà non fosse cambiato
niente. Se quel numero è molto piccolo (la soglia abituale è
$0{,}05$: se nulla fosse cambiato, uno scarto così comparirebbe meno di cinque
volte su cento), si conclude che qualcosa è cambiato davvero. Sembra la spia
perfetta; con i numeri di un servizio vero, invece, suona sempre.

Il motivo è che il $p$-value non dipende solo da quanto le cose sono cambiate,
ma anche da quanti dati hai esaminato. Con pochi dati un piccolo scarto può
benissimo essere frutto del caso; con moltissimi dati lo stesso identico scarto
non può più esserlo, e il test lo dichiara reale.

Lo si vede sul mese 1 della figura, quello in cui la deriva è appena
cominciata: lì il segmento $D$ vale sei centesimi, molto meno dei dieci
centesimi della soglia. Immagina ora di ripetere la misura di quello stesso mese
duemila volte, estraendo ogni volta dati diversi. Con duemila dati per finestra,
il test dichiara «è cambiato!» in circa il $99\%$ di quelle duemila
ripetizioni. Con cinquecento dati per finestra, e la stessa identica deriva, lo
dichiara soltanto in poco più della metà dei casi. Fra le due situazioni è
cambiata la quantità di dati che avevi a disposizione, non il mondo.

In conclusione, il $p$-value risponde alla domanda «è cambiato qualcosa?», e in
un servizio vero la risposta è quasi sempre sì. A chi deve decidere serve
invece la risposta a un'altra domanda, «è cambiato *abbastanza* da creare un
problema?», e per rispondere si parte dall'ampiezza del segmento, tenendo conto
di quanto il modello dipende da quella colonna.

`````

`````{tab} Superiore

L'altro numero è il $p$-value, e fra i sei mesi della deriva basta il primo a
mostrare l'eccesso di potenza del test. Il valore critico al cinque per cento,
che per finestre di uguale numerosità vale circa $1{,}36\sqrt{2/n}$, con
$n = 2000$ scende a $0{,}043$: meno della metà della soglia di ampiezza
disegnata, e già sotto il $D$ del mese 1, che vale $0{,}060$. Per due normali di
uguale varianza, sfalsate di $\Delta$ deviazioni standard, il massimo cade a
metà strada e vale $D = 2\Phi(\Delta/2) - 1$, dove $\Phi$ è la funzione di
ripartizione della normale standard; per $\Delta = 0{,}15$ si ottiene
$0{,}060$. Il test, dunque, rifiuta l'ipotesi nulla quando l'occhio non vede
ancora nessuna differenza.

Una simulazione riproduce quel mese con due normali di uguale varianza,
sfalsate di $0{,}15$ deviazioni standard (lo scostamento del mese 1): duemila
ripetizioni, prima con duemila e poi con cinquecento osservazioni per finestra.

```python
import numpy as np
from scipy.stats import ks_2samp

rng = np.random.default_rng(0)
for n in (2000, 500):
    p = np.array([ks_2samp(rng.normal(0, 1, n), rng.normal(0.15, 1, n)).pvalue
                  for _ in range(2000)])
    print(f"n = {n}: rifiuti al 5% = {(p < 0.05).mean():.1%}, "
          f"p mediano = {np.median(p):.1e}")
```

```text
n = 2000: rifiuti al 5% = 98.7%, p mediano = 8.3e-05
n = 500: rifiuti al 5% = 52.7%, p mediano = 5.0e-02
```

Con duemila osservazioni il test rifiuta quasi sempre, con un $p$ mediano
dell'ordine di $10^{-4}$. Con cinquecento, a parità di deriva, i rifiuti
scendono a poco più della metà delle prove e il $p$ mediano risale attorno a
$5\cdot 10^{-2}$. Lo scostamento è lo stesso nei due casi; a cambiare è la
numerosità del campione, e con essa la potenza del test.

`````

Diamo per scelte le finestre e traduciamo in poche righe eseguibili le altre due
decisioni, la soglia e la localizzazione. Il codice confronta una finestra di
riferimento con una finestra corrente in cui iniettiamo di proposito una deriva
su una sola *feature*. Calcola l'AUC del detective come indicatore globale,
stampa un allarme se l'AUC supera la soglia e, in caso di allarme, esegue un KS
per ogni colonna per dire *quale* *feature* è cambiata. Alla fine ci sono due
prove su una tabella più larga, di quaranta colonne, che mostrano dove il
detective arriva e dove no.

```python
import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)

# Finestra di riferimento (il "passato" su cui il modello e' tarato)
# e finestra corrente (le ultime richieste arrivate in produzione).
n, d = 2000, 4
riferimento = rng.normal(0.0, 1.0, size=(n, d))
corrente = rng.normal(0.0, 1.0, size=(n, d))
corrente[:, 1] += 1.2   # drift iniettato solo sulla feature 1

def punteggio_drift(rif, cur):
    """AUC del detective: quanto e' facile distinguere le due finestre."""
    X = np.vstack([rif, cur])
    y = np.hstack([np.zeros(len(rif)), np.ones(len(cur))])
    detective = HistGradientBoostingClassifier(random_state=0)
    return cross_val_score(detective, X, y, cv=5, scoring="roc_auc").mean()

SOGLIA = 0.65  # AUC oltre la quale scatta l'allarme
auc = punteggio_drift(riferimento, corrente)
print(f"AUC detective = {auc:.3f}")

if auc > SOGLIA:
    print(f"ALLARME: drift rilevato (AUC {auc:.3f} > {SOGLIA})")
    # Localizziamo: un test di Kolmogorov-Smirnov per ogni feature.
    for j in range(d):
        stat, p = ks_2samp(riferimento[:, j], corrente[:, j])
        # si segnala sull'ampiezza, non sul p-value: a questa taglia di
        # finestra il p e' minuscolo anche su scostamenti che nessuno sente
        sospetta = "  <-- sospetta" if stat > 0.10 else ""
        print(f"  feature {j}: KS={stat:.3f}  p={p:.1e}{sospetta}")
else:
    print("Nessun drift rilevabile: il detective non distingue le finestre.")

# Dove il detective arriva e dove no: quaranta colonne, e lo stesso
# scostamento per colonna (0,15 deviazioni standard) prima su una colonna
# sola, poi su tutte e quaranta. Il KS si legge sulle colonne DERIVATE, non sul
# massimo delle quaranta: il massimo cresce con quante colonne guardi, quindi
# confrontarlo fra i due casi misurerebbe la selezione e non la deriva.
n_colonne = 40
rif40 = rng.normal(0.0, 1.0, size=(n, n_colonne))
for etichetta, derivate in [("su una colonna sola", [1]),
                            ("su tutte e quaranta", list(range(n_colonne)))]:
    cur40 = rng.normal(0.0, 1.0, size=(n, n_colonne))
    cur40[:, derivate] += 0.15
    ks = [ks_2samp(rif40[:, j], cur40[:, j]).statistic for j in range(n_colonne)]
    tipico = sorted(ks[j] for j in derivate)[len(derivate) // 2]
    print(f"deriva {etichetta:19}: AUC = {punteggio_drift(rif40, cur40):.3f}, "
          f"KS tipico delle derivate = {tipico:.3f}, "
          f"colonne oltre la soglia: {sum(v > 0.10 for v in ks)}")
```

```text
AUC detective = 0.775
ALLARME: drift rilevato (AUC 0.775 > 0.65)
  feature 0: KS=0.028  p=4.1e-01
  feature 1: KS=0.447  p=3.2e-180  <-- sospetta
  feature 2: KS=0.020  p=7.9e-01
  feature 3: KS=0.022  p=7.2e-01
deriva su una colonna sola: AUC = 0.502, KS tipico delle derivate = 0.079, colonne oltre la soglia: 0
deriva su tutte e quaranta: AUC = 0.698, KS tipico delle derivate = 0.074, colonne oltre la soglia: 1
```

Il programma stampa `AUC detective = 0.775`, un valore ben oltre la soglia di
$0{,}65$, e l'allarme scatta. Il controllo colonna per colonna, cioè lo stesso
KS della {numref}`fig-deriva-ks`, indica senza esitazioni la colonna 1 e
scagiona le altre tre. Su quella colonna lo scarto massimo fra le due curve vale
$0{,}45$; sulle altre resta attorno a due o tre centesimi, cioè al livello che
il caso produce da solo. Il valore $0{,}45$ è più grande dello $0{,}40$ della
figura perché qui lo scostamento non è cresciuto nell'arco di sei mesi: lo
abbiamo iniettato tutto in una volta, e in misura maggiore.

Le due prove su quaranta colonne usano uno scostamento piccolo: quindici
centesimi di deviazione standard, un movimento minimo rispetto alle
oscillazioni che quei numeri hanno già per effetto del caso. Le colonne
interessate si spostano della stessa quantità nei due casi, e infatti il KS
tipico è quasi identico, `0.079` contro `0.074` (un po’ sopra lo $0{,}06$ del
mese 1 della figura, che ha lo stesso spostamento: su campioni finiti il
massimo raccoglie anche il rumore). Il controllo colonna per colonna vede
quindi la stessa cosa tutte e due le volte, e tutte e due le volte non riesce a
dire niente di utile. Nel primo caso nessuna colonna supera la soglia di
allarme di $0{,}10$; nel secondo ne supera una sola, e chi guardasse quella
cercherebbe la causa in una colonna, mentre a muoversi sono tutte e quaranta.

A cambiare è la risposta del detective: passa da `AUC = 0.502`, cioè il livello
del caso, quando lo scostamento tocca una colonna sola, a `AUC = 0.698` quando
lo stesso scostamento tocca tutte e quaranta, e in questo secondo caso
l'allarme scatta. Sommando quaranta indizi piccoli, il detective ottiene un
segnale che nessuno dei quaranta, da solo, poteva dargli.

Il confronto, però, non va letto come una gara alla pari. Nella seconda prova
si muovono quaranta colonne invece di una, quindi il mondo si è spostato di
più: la distanza fra i centri delle due nuvole di punti cresce come la radice
del numero di colonne, e vale $0{,}15\sqrt{40} \approx 0{,}95$ deviazioni
standard invece di $0{,}15$. Non si tratta, cioè, della deriva di prima
suddivisa fra più colonne. È tuttavia proprio il caso che interessa, perché una
deriva vera si presenta così, un po’ dappertutto: il merito del detective sta
nel coglierla, mentre il controllo colonna per colonna, davanti allo stesso
identico movimento, non vede niente di utile.

Il codice è lo scheletro di un sistema di monitoraggio reale: la stessa
funzione, eseguita ogni ora sulla finestra scorrevole, produce una serie
storica dell'indicatore di drift, su cui si possono impostare gli allarmi.
Contiene però due semplificazioni didattiche che in un sistema vero avrebbero
conseguenze gravi, ed è abbastanza breve da invogliare chi lo legge a copiarlo
così com'è.

La prima semplificazione è la condizione d'ingresso: qui i test per singola
*feature* si eseguono solo se l'indicatore globale ha superato la soglia. Così
il codice si legge facilmente, ma copiarlo è pericoloso. Un cambiamento
piccolo, concentrato su una sola colonna fra molte, può lasciare l'indicatore
globale al livello del caso; in quella situazione il programma non esamina
nessuna colonna e stampa che va tutto bene. È il silenzio più dannoso
possibile, perché è un silenzio *dichiarato*: il programma afferma di non aver
trovato deriva, e nessuna colonna è stata esaminata. Un sistema vero calcola
sempre i test per colonna, e tratta l'indicatore globale come un indizio fra
gli altri, non come l'interruttore che decide se guardare.

La seconda semplificazione riguarda il controllo colonna per colonna, che è
necessario ma non sufficiente. Guarda una colonna alla volta, e quindi non vede
i cambiamenti che riguardano il rapporto fra le colonne. Se altezza e peso
continuano a distribuirsi ciascuno come prima, ma smettono di crescere insieme,
ogni singola colonna appare invariata, mentre il detective, che le considera
insieme, dà l'allarme. In questo caso la conclusione giusta non è «falso
allarme», ma un cambiamento nelle dipendenze, da cercare con strumenti adatti a
misurarle (la *permutation importance* delle colonne, cioè quanto peggiora il
detective se se ne rimescola una, e le correlazioni a coppie).

Resta un'ultima cautela, la stessa già vista in «Quando i dati cambiano», ma
più severa di come la si presenta di solito. Il detective è addestrato sui soli
ingressi, e quindi rileva soltanto che è cambiato il tipo di richieste in
arrivo. Non distingue un cambiamento innocuo da uno che peggiora le predizioni,
e non distingue nemmeno le tre famiglie fra loro. Anche un puro cambiamento
nelle proporzioni delle risposte giuste (il *label shift*) lo sposta, per una
ragione semplice: se le frodi passano da una su cento a una su dieci, fra le
richieste in arrivo quelle che *assomigliano* a una frode diventano più
numerose. Il detective non vede le risposte, ma vede quelle richieste, e quindi
se ne accorge, anche se molto poco.

Con quel salto, infatti, cambiano nove richieste in arrivo su cento. Uno scarto
così non porta l'indicatore globale a $0{,}55$ nemmeno nel caso più favorevole,
in cui frodi e richieste oneste si distinguono a colpo d'occhio: su quei nove
casi il detective indovina sempre, sugli altri novantuno tira a indovinare e ci
prende una volta su due, e $0{,}09 \times 1 + 0{,}91 \times 0{,}5 \approx
0{,}545$. Il valore resta sotto qualunque soglia si usi in pratica: il label
shift sposta il detective, ma non abbastanza da farlo suonare. Del concept
shift puro, poi, non vede niente, perché lì gli ingressi restano identici ed è
cambiata soltanto la regola che lega la richiesta alla risposta giusta.

Per distinguere i tre casi servono ancora le etichette vere del terzo
livello. Per il label shift, però, bastano le predizioni. Se le richieste di
ciascuna classe restano fatte come prima (in formule, $P(\mathbf{x}\mid y)$ non
cambia), le proporzioni delle classi *predette* in produzione dipendono da
quelle *vere* attraverso la matrice di confusione del modello, stimata una volta
per tutte su dati di validazione etichettati. Invertendo quella relazione, cosa
possibile se il modello distingue le classi, si stimano le proporzioni vere
senza nessuna etichetta nuova {cite}`lipton2018detecting`, come in
{doc}`Quando i dati cambiano </MachineLearning/dati-che-cambiano>`. [Il
monitoraggio statistico è un allarme precoce, non un verdetto]{.pt-matita}.

### Wasserstein e Gini: quanta strada, e quanto bene ordina

Il KS considera lo scarto più grande fra le due curve cumulate, e non vede a
quale distanza i dati si sono spostati. La **distanza di Wasserstein**, già
incontrata nelle {doc}`GAN </GAN/come-funziona>` come la fatica di trasformare
un mucchio di sabbia in un altro, misura proprio questa distanza. Quando poi
arrivano le etichette, la deriva si misura sulla prestazione, con indici che
nel credito hanno nomi propri: il KS fra i punteggi dei buoni e dei cattivi
pagatori, e il **Gini**, che con l'indice di Gini degli
{doc}`alberi di decisione </MachineLearning/alberi-ensemble>` condivide il nome
e l'autore, ma ha un altro scopo.

`````{tab} Elementare

Il segmento del KS guarda un punto solo, quello in cui le due curve sono più
lontane. Un'altra misura guarda invece tutta la striscia compresa fra le due
curve e ne calcola l'area. È il movimento terra delle GAN: quanta strada
dovrebbero percorrere in media i dati di oggi per tornare dove stavano ieri. Si
misura nell'unità della colonna: in euro, se la colonna è un importo.

Le due misure vedono cose diverse. Se tutti i clienti spendono un po’ di più, le
curve si scostano di poco lungo tutto il percorso, e il KS se ne accorge. Se
invece due clienti su cento cominciano a spendere cifre lontanissime da quelle
di prima, le curve restano quasi sovrapposte, perché a muoversi sono pochi, e
il KS quasi non nota la differenza. La strada percorsa, al contrario, può
essere la stessa del primo caso, perché quei pochi vanno molto lontano. Per la
stessa ragione, però, basta un solo valore assurdo, come un importo scritto con
sei zeri di troppo, a gonfiarla.

Quando poi arrivano le risposte vere, si guarda la prestazione del modello su
un gruppo di clienti alla volta. Nel credito le domande sono due.

La prima domanda è se il modello mette ancora i cattivi pagatori in cima alla
lista. Per rispondere si scelgono a caso un cattivo pagatore e un buon
pagatore, e si guarda quale dei due ha il punteggio più alto: la frequenza con
cui il punteggio più alto è quello del cattivo pagatore è l'AUC. Nel credito la
si riscala, calcolando due volte l'AUC meno uno, in modo che un modello che
tira a indovinare valga zero e uno perfetto valga uno: questo numero si chiama
Gini.

Il Gini si vede anche su un grafico, la curva CAP. Si ordinano i clienti dal
punteggio più alto al più basso, e si segna quanti cattivi pagatori sono già
stati individuati dopo il primo dieci per cento della fila, dopo il primo
venti, e così via. Un modello perfetto li individua tutti in testa alla fila,
uno che tira a indovinare li individua in proporzione; il Gini è l'area che la
curva guadagna rispetto al caso, divisa per quella che guadagnerebbe il modello
perfetto.

La seconda domanda è quanto siano separati i punteggi dei buoni pagatori da
quelli dei cattivi. La risposta la dà lo stesso KS di prima, applicato a due
gruppi di clienti invece che a ieri e oggi. Il KS guarda il solo punto della
lista in cui i due gruppi sono più separati, mentre l'AUC e il Gini guardano la
lista intera.

Questo Gini non va confuso con l'indice di Gini degli alberi di decisione, che
misura quanto è mescolato un gruppo. I due indici hanno in comune il nome e
l'autore, Corrado Gini, statistico italiano. Nel 1912 Gini propose la formula
usata negli alberi, per misurare quanto è vario un carattere come il colore
degli occhi; due anni dopo propose il rapporto fra aree da cui deriva l'indice
del credito.

`````

`````{tab} Superiore

Siano $F$ e $G$ le funzioni di ripartizione di due distribuzioni su
$\mathbb{R}$. La distanza di Wasserstein fra le due vale

$$
W_1(F, G) = \int_{-\infty}^{+\infty} \lvert F(x) - G(x) \rvert \, dx,
$$

mentre la statistica KS è $\sup_x \lvert F(x) - G(x) \rvert$: la stessa
differenza, integrata invece che massimizzata {cite}`ramdas2017wasserstein`. In
una dimensione il trasporto ottimo abbina fra loro i quantili dello stesso
ordine, e l'estremo inferiore sui piani di trasporto che compare nella
Wasserstein GAN si riduce a questo integrale. $W_1$ si misura nell'unità della
colonna e cresce con la distanza a cui la massa si sposta: per questo è
sensibile alle code, e per lo stesso motivo non è limitata superiormente, tanto
che un solo valore aberrante può dominarla. Il KS, al contrario, è
adimensionale, limitato superiormente da uno e invariante per trasformazioni
monotone della colonna, e misura quanta massa, al netto, ha attraversato il
punto in cui le due ripartizioni sono più lontane, non quanta strada ha fatto.

Per confrontare $W_1$ fra colonne diverse la si divide per una scala di
riferimento, per esempio la deviazione standard nella finestra di riferimento.
La soglia, che a differenza di quelle del PSI non ha un valore convenzionale, si
decide in base al significato pratico della colonna. La funzione
`scipy.stats.wasserstein_distance` calcola l'integrale sulle ripartizioni
empiriche.

Quando le etichette sono disponibili, la deriva delle prestazioni si misura per
sottopopolazione. Siano $s$ il punteggio, e $F_1$ e $F_0$ le sue funzioni di
ripartizione fra i cattivi e fra i buoni pagatori. L'AUC è $P(s^{(1)} >
s^{(0)})$, dove $s^{(1)}$ e $s^{(0)}$ sono i punteggi di un cattivo e di un
buon pagatore presi a caso, con metà peso ai pari merito. Il KS di un modello
di punteggio è $\max_t \lvert F_1(t) - F_0(t) \rvert$, cioè
$\max_t\,\big(\mathrm{TPR}(t) - \mathrm{FPR}(t)\big)$ quando i cattivi stanno
in alto: è la massima distanza verticale della curva ROC dalla diagonale, e
dipende da una soglia sola. Il Gini del credito è l’*accuracy ratio* della
curva CAP (quota di cattivi intercettati in funzione della quota di clienti
scartati, partendo dal punteggio più alto), cioè l'area compresa fra la curva
del modello e la diagonale, divisa per quella del modello perfetto. Vale
$2\,\mathrm{AUC} - 1$ {cite}`engelmann2003measuring` e ricalca il rapporto di
concentrazione che Gini definì sulla curva di Lorenz {cite}`gini1914misura`,
trasportato dalla distribuzione dei redditi a quella dei cattivi pagatori.

Il Gini del credito condivide l'autore con l'impurità degli alberi,
$1 - \sum_k p_k^2$: l'impurità è l'indice di mutabilità che Gini aveva proposto
nel 1912 per i caratteri qualitativi {cite}`gini1912variabilita`. AUC, Gini e
KS crescono tutti con la separazione fra le classi, ma non sono intercambiabili:
i primi due considerano l'ordinamento su tutte le soglie, il terzo la soglia
migliore.

`````

Il codice confronta con il KS e con la distanza di Wasserstein due derive
diverse, su una colonna già riscalata in modo che la sua larghezza tipica, la
deviazione standard, valga uno. Nella prima deriva tutti i clienti si spostano
di due decimi, nella seconda due clienti su cento si spostano di dieci. Poi, su
un modello di punteggio con un cattivo pagatore su dieci, il codice calcola
l'AUC, il Gini (sia come $2\,\mathrm{AUC} - 1$ sia come rapporto di aree della
curva CAP) e il KS fra i punteggi delle due classi.

```python
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
n = 20000
riferimento = rng.normal(0, 1, n)                  # una colonna già riscalata: l'unità è la deviazione standard
# due derive diverse: tutti un po' più in là, oppure pochi molto lontano
tutti_poco = riferimento + 0.2
pochi_molto = riferimento.copy()
pochi_molto[: n // 50] += 10                       # due clienti su cento, dieci unità più in là
for nome, corrente in [("tutti di 0,2", tutti_poco), ("il 2% di 10", pochi_molto)]:
    print(f"{nome:13}: KS {ks_2samp(riferimento, corrente).statistic:.3f},"
          f" Wasserstein {wasserstein_distance(riferimento, corrente):.3f}")

# prestazioni, quando arrivano le etichette: punteggi dei buoni e dei cattivi pagatori
cattivo = rng.random(n) < 0.1
punteggio = rng.normal(0, 1, n) + 1.2 * cattivo
auc = roc_auc_score(cattivo, punteggio)
# il Gini del credito dalla curva CAP: quota di cattivi presi contro quota di clienti scartati
ordine = np.argsort(-punteggio)
presi = np.r_[0, np.cumsum(cattivo[ordine])] / cattivo.sum()
scartati = np.linspace(0, 1, n + 1)
area = np.sum((presi[1:] + presi[:-1]) / 2 * np.diff(scartati)) - 0.5   # sopra la diagonale
perfetta = 0.5 * (1 - cattivo.mean())                                      # il modello perfetto
print(f"AUC {auc:.4f}; 2 AUC - 1 = {2 * auc - 1:.4f}; Gini dalla curva CAP = {area / perfetta:.4f}")
print(f"KS fra i punteggi dei buoni e dei cattivi: "
      f"{ks_2samp(punteggio[cattivo], punteggio[~cattivo]).statistic:.3f}")
```

```text
tutti di 0,2 : KS 0.082, Wasserstein 0.200
il 2% di 10  : KS 0.020, Wasserstein 0.200
AUC 0.8083; 2 AUC - 1 = 0.6166; Gini dalla curva CAP = 0.6166
KS fra i punteggi dei buoni e dei cattivi: 0.469
```

[In tutte e due le derive la strada percorsa è la stessa, $0{,}200$ deviazioni
standard, mentre il KS le vede in modo diverso]{.pt-matita}: $0{,}082$ la
prima, $0{,}020$ la seconda, cioè quattro volte meno per lo stesso spostamento
complessivo. Con la soglia di $0{,}10$ un allarme fondato soltanto sul KS
resterebbe silenzioso in entrambi i casi. Per cogliere la seconda deriva
bisognerebbe abbassarla a due centesimi, che con finestre da duemila record è
il livello del rumore. Eppure due clienti su cento si sono spostati di dieci
deviazioni standard. Quanto alle prestazioni, il Gini calcolato con le aree
della curva CAP coincide con $2\,\mathrm{AUC} - 1$ fino all'ultima cifra
stampata, $0{,}6166$. Il KS fra le due classi, $0{,}469$, misura la stessa
separazione considerando la soglia migliore invece di tutte.

### Quando è cambiato: la somma che si accumula

Il confronto fra due finestre risponde alla domanda «le due settimane sono
diverse?», e risponde tardi, quando la finestra corrente si è riempita di dati
nuovi. Per accorgersi del *momento* in cui qualcosa cambia serve un altro
metodo, che esamina i dati uno alla volta, man mano che arrivano. È il
**rilevamento dei cambi** (*change-point detection*), che coglie mentre avviene
un {doc}`cambio di regime </SerieTemporali/overview>`, cioè il momento in cui
una serie cambia comportamento e non torna più com'era.

Il metodo nasce dal controllo di qualità in fabbrica. Lì le carte di controllo
di Shewhart, grafici su cui si segnava la misura di ogni lotto di pezzi,
giudicavano ogni lotto separatamente {cite}`shewhart1931economic`. Lo strumento
classico del rilevamento dei cambi è invece la somma cumulata (*CUSUM*, da
*cumulative sum*), che Ewan Page propose nel 1954 per accumulare l'evidenza da
un lotto all'altro {cite}`page1954continuous`.

`````{tab} Elementare

Ogni sera il gestore di un servizio guarda di quanto l'errore del modello ha
superato il livello che considera normale, toglie a questa differenza un
piccolo margine di tolleranza e annota il risultato su un registro che tiene il
totale. Se il normale è 10, stasera l'errore è 11 e il margine è un quarto,
annota 0,75; se domani l'errore è 9,5, annota 9,5 meno 10 meno un quarto, cioè
meno 0,75, e il totale torna a zero. Il registro ha una sola regola in più: il
totale non scende mai sotto zero. Così un mese tranquillo non accumula una
riserva di valori negativi, da cui un peggioramento dovrebbe prima risalire.
Quando il totale supera una soglia, suona l'allarme
({numref}`fig-somma-che-si-accumula`).

Una sera storta isolata aggiunge qualcosa al totale, e le sere normali che
seguono lo tolgono di nuovo, perché ognuna sottrae il margine. Un peggioramento
piccolo ma costante, che nessuna sera da sola farebbe notare, aggiunge invece un
poco ogni sera, e il totale sale finché l'allarme suona. A quel punto il
registro fornisce anche una stima del momento in cui il mondo è cambiato: la
sera successiva all'ultima in cui il totale stava a zero, perché da lì non ci è
più tornato. È la sera più verosimile, non una data certa.

Se la risposta giusta arriva dopo settimane, gli errori della sera non si
possono contare. Il gestore tiene allora il registro su una spia che si legge
subito, per esempio la lunghezza media delle email arrivate, e annota di quanto
supera il valore normale, meno il margine.

Il gestore misura tutto in punti, e un punto è quanto oscillano di solito le
sere normali (la loro larghezza tipica, cioè la deviazione standard). Il
margine è la metà del peggioramento che vuole cogliere: per un errore salito di
mezzo punto mette un quarto, a metà strada fra il livello normale e quello
peggiorato. In una sera normale il registro perde allora in media un quarto, e
resta vicino a zero; in una sera peggiorata guadagna in media un quarto, e sale.
Se il modello peggiora meno del margine, il registro in media non sale, e suona
solo dopo una serie di sere sfortunate, come succede per un falso allarme.

Il registro guarda in un verso solo: si accorge di un numero che sale, non di
uno che scende. Se la spia può peggiorare in tutti e due i versi, il gestore
tiene un secondo registro, speculare al primo; con la stessa soglia sui due
registri, però, deve aspettarsi il doppio dei falsi allarmi.

Resta da scegliere la soglia, e qualunque valore ha uno svantaggio. Con una
soglia bassa l'allarme suona presto quando qualcosa cambia davvero, ma sveglia
il gestore anche per una serie sfortunata di sere normali; con una soglia alta
i falsi allarmi diventano rari, ma l'allarme vero arriva tardi. I due effetti,
però, non crescono alla stessa velocità. In una simulazione al computer, con
mille registri tenuti su sere inventate, portare la soglia da quattro a otto
punti moltiplica quasi per dieci il tempo fra un falso allarme e l'altro, e fa
poco più che raddoppiare il ritardo. Un registro più rapido non esiste: un
teorema garantisce che, a parità di falsi allarmi, nessun'altra regola si
accorge prima di un peggioramento di quella entità, nel caso peggiore.

Il registro si fida di tre cose che gli dice il gestore: il livello normale,
misurato su un periodo tranquillo; quanto oscillano di solito le sere; e che
ogni sera sia indipendente dalle altre. Sull'oscillazione basta un piccolo
errore per sbagliare di molto: se le sere oscillano un po’ più di quanto il
gestore crede, è come avere una soglia più bassa, e i falsi allarmi crescono in
fretta. Sull'indipendenza si sbaglia invece nelle settimane di festa, quando le
sere storte arrivano tutte insieme, per una ragione che poi passerà. Gli errori
sono saliti davvero, e il registro somma e suona, perché non sa distinguere una
serie di sere storte destinata a finire da quella di un mondo cambiato.

`````

`````{tab} Superiore

Siano $x_1, x_2, \dots$ osservazioni indipendenti di una statistica del flusso
(l'errore giornaliero, quando le etichette arrivano in tempo, oppure una
statistica del secondo livello, che non le richiede), con densità $p_0$ prima
del cambio e $p_1$ dopo, a partire da un istante ignoto $\nu$. La statistica
CUSUM accumula il logaritmo del rapporto di verosimiglianza,
$z_t = \log\big(p_1(x_t)/p_0(x_t)\big)$, e torna a zero ogni volta che
scenderebbe sotto zero ({numref}`fig-somma-che-si-accumula`):

$$
S_t = \max\big(0,\; S_{t-1} + z_t\big), \qquad S_0 = 0,
\qquad \tau = \inf\{t : S_t > h\}.
$$

Per osservazioni gaussiane di varianza nota $\sigma^2$ e un aumento della media
da $\mu_0$ a $\mu_0+\delta$, si ha $z_t = (\delta/\sigma^2)\,(x_t - \mu_0 -
\delta/2)$. Dividendo per $\delta/\sigma^2$ sia la somma sia la soglia, la
regola diventa $S_t = \max\big(0, S_{t-1} + x_t - \mu_0 - k\big)$ con $k =
\delta/2$ (il *valore di riferimento*), e la soglia si esprime nell'unità di
$x$: nella simulazione sulla soglia, $h = 8$ in unità di $x$ corrisponde a $4$
sulla scala del logaritmo del rapporto di verosimiglianza. Le due grandezze fra
cui si cerca il compromesso sono la durata media fino a un falso allarme
(*average run length*), $\mathrm{ARL}_0 = \mathbb{E}_\infty[\tau]$, dove il
pedice indica che il cambio non arriva mai, e il ritardo nel caso peggiore
rispetto all'istante del cambio e alla storia che lo precede,

$$
\bar{\mathbb{E}}_1[\tau] = \sup_{\nu \ge 1}\;\operatorname{ess\,sup}\;
\mathbb{E}_\nu\big[(\tau - \nu + 1)^+ \mid x_1, \dots, x_{\nu-1}\big].
$$

Lorden {cite}`lorden1971procedures` ha mostrato che, fra le procedure con
$\mathrm{ARL}_0 \ge \gamma$, questo ritardo non scende sotto
$(\log\gamma / I)\,\big(1+o(1)\big)$ per $\gamma \to \infty$, dove
$I = \mathrm{KL}(p_1\,\|\,p_0) = \delta^2/(2\sigma^2)$ nel caso gaussiano, e che
la CUSUM raggiunge questo limite. Moustakides {cite}`moustakides1986optimal` ne
ha poi dimostrato l'ottimalità esatta, per ogni $\gamma$, secondo lo stesso
criterio. Per la CUSUM il caso peggiore è il cambio che arriva quando la somma è
a zero. Dal risultato di Lorden segue che il ritardo cresce come il logaritmo
di $\mathrm{ARL}_0$: la soglia $h$ entra linearmente nel ritardo ed
esponenzialmente in $\mathrm{ARL}_0$. Il limite, però, è asintotico: con i
valori della simulazione ($\gamma = 706$, $I = 0{,}125$) dà
$\log\gamma/I \approx 52$ giorni, quasi il doppio dei $27{,}6$ misurati, perché
a soglie così basse il fattore $1+o(1)$ conta ancora.

Per scegliere $h$ senza simulare, nel caso gaussiano con $\sigma = 1$ si può
usare l'approssimazione di Siegmund {cite}`siegmund1985sequential`,

$$
\mathrm{ARL}_0 \approx \frac{e^{2kb} - 2kb - 1}{2k^2}, \qquad b = h + 1{,}166,
$$

che con $k = 0{,}25$ dà circa $77$ per $h = 4$ e $738$ per $h = 8$, contro i
$72$ e i $706$ della simulazione. La regola così scritta vede soltanto gli
aumenti della media. Per una statistica che può peggiorare in tutti e due i
versi se ne usano due, speculari, e i loro falsi allarmi si sommano:
$1/\mathrm{ARL}_0 = 1/\mathrm{ARL}_0^{+} + 1/\mathrm{ARL}_0^{-}$, e a soglie
uguali il tempo medio fra un falso allarme e il successivo si dimezza.

La stessa regola si può scrivere anche come la somma cumulata degli scarti,
$m_t = \sum_{s \le t}(x_s - \mu_0 - k)$, meno il suo minimo storico: $S_t =
m_t - \min_{0 \le s \le t} m_s$, con $m_0 = 0$. È la forma che porta il nome di
Page e Hinkley. Sui flussi di dati la si usa di solito con la media progressiva
delle osservazioni viste fino a quel momento, $\bar{x}_t = \frac{1}{t}\sum_{s
\le t} x_s$, al posto di $\mu_0$, che così non occorre conoscere in anticipo.
Lo svantaggio è che dopo il cambio $\bar{x}_t$ si sposta verso la media nuova e
assorbe una parte dello scarto, tanto più quanto prima il cambio arriva nel
flusso.

Questa forma risponde anche alla domanda su quando il cambio è avvenuto. Quando
l'allarme scatta all'istante $\tau$, con $p_0$ e $p_1$ noti, la stima di massima
verosimiglianza dell'istante del cambio è il giorno successivo all'ultimo
minimo, $\hat\nu = 1 + \arg\min_{0 \le s < \tau} m_s$, cioè il giorno dopo
l'ultima volta in cui $S$ era a zero. Hinkley ne ha studiato la distribuzione
{cite}`hinkley1971inference`.

I punti deboli della regola sono le sue ipotesi. La prima è che si conosca
$\delta$, perché $k$ va calibrato sull'entità del cambio da cogliere: un cambio
più piccolo di $k$ dà alla somma una deriva negativa, e l'allarme arriva solo
grazie alle fluttuazioni, come un falso allarme, ma più spesso, con un ritardo
che cresce esponenzialmente con $h$. Servono poi $\mu_0$ e $\sigma$, stimati
sulla finestra di riferimento. Nella ricorsione $\sigma$ non compare, ma è su
di esso che si calibra $h$, e $\mathrm{ARL}_0$ cresce esponenzialmente con
$2kh/\sigma^2$, che è la soglia nella scala del logaritmo del rapporto di
verosimiglianza: un piccolo errore su $\sigma$ lo sposta quindi di un fattore
grande. Serve infine l'indipendenza. Con un'autocorrelazione positiva le somme
parziali hanno una varianza maggiore di quella su cui la soglia è calibrata
($(1+\phi)/(1-\phi)$ volte, per un AR(1) di coefficiente $\phi$), le escursioni
si allungano e i falsi allarmi si moltiplicano; un'autocorrelazione negativa
produce l'effetto contrario.

`````

```{figure} ../figures/somma-che-si-accumula.svg
:name: fig-somma-che-si-accumula
:alt: "Animazione in due fasce sovrapposte. In alto, un giorno dopo l'altro compaiono puntini teal che oscillano attorno a una linea, e dopo una linea verticale segnata qui cambia si spostano appena verso l'alto; in basso, una spezzata terracotta traccia la somma cumulata, che prima del cambio sale e ricade restando sotto una linea tratteggiata, la soglia, e dopo il cambio, tornata a zero un'ultima volta, sale fino a oltrepassarla, dove compare un segno di allarme."
:width: 92%

In alto l'errore di ogni giorno, in basso la somma cumulata, che non scende mai
sotto zero. Finché il modello va come sempre la somma sale e ricade senza
arrivare alla soglia; dopo il cambio il peggioramento è piccolo giorno per
giorno ma si accumula, e la somma supera la soglia qualche settimana più tardi.
Dopo il cambio torna a zero un'ultima volta, perché il peggioramento è piccolo
e ogni tanto l'errore resta basso: da lì non ci torna più, e il giorno
successivo è la stima dell'inizio del cambio, qui qualche giorno dopo quello
vero. Il flusso è simulato: dopo il cambio l'errore sale di mezza deviazione
standard, il margine è un quarto e la soglia $h$ vale otto, come nell'ultima
prova con mille flussi simulati.
```

Su mille flussi simulati si misura l'effetto della soglia su due grandezze:
quanto si aspetta in media un falso allarme quando niente è cambiato, e quanto
impiega l'allarme a suonare quando la media è salita di mezza deviazione
standard.

```python
import numpy as np

rng = np.random.default_rng(0)

def cusum(X, k, h):
    """Somma cumulata di Page su molte serie insieme (una per riga):
    S_t = max(0, S_{t-1} + x_t - k), allarme al primo S_t > h.
    Restituisce, per ogni serie, il giorno dell'allarme contato da 1
    (-1 se non scatta)."""
    S = np.zeros(X.shape[0])
    allarme = np.full(X.shape[0], -1)
    for t in range(X.shape[1]):
        S = np.maximum(0.0, S + X[:, t] - k)
        allarme[(S > h) & (allarme < 0)] = t + 1
    return allarme

K = 0.25                              # metà del peggioramento da cogliere (0,5)
for h in (2, 4, 8):
    quiete = rng.normal(0, 1, size=(1000, 5000))      # niente è cambiato
    falsi = cusum(quiete, K, h)
    tra_un_falso_e_laltro = np.where(falsi < 0, 5000, falsi).mean()
    dopo = rng.normal(0.5, 1, size=(1000, 1000))      # la media è salita di 0,5
    ritardo = cusum(dopo, K, h)
    assert (ritardo >= 0).all()                       # dopo il cambio suona sempre
    print(f"soglia h = {h}: un falso allarme ogni {tra_un_falso_e_laltro:4.0f} giorni"
          f" in media; dopo il cambio suona in {ritardo.mean():4.1f} giorni")
```

```text
soglia h = 2: un falso allarme ogni   18 giorni in media; dopo il cambio suona in  6.4 giorni
soglia h = 4: un falso allarme ogni   72 giorni in media; dopo il cambio suona in 13.6 giorni
soglia h = 8: un falso allarme ogni  706 giorni in media; dopo il cambio suona in 27.6 giorni
```

Passando da $h = 4$ a $h = 8$, i giorni fra un falso allarme e l'altro salgono
da $72$ a $706$, quasi dieci volte tanto, mentre il ritardo sale da $13{,}6$ a
$27{,}6$ giorni, poco più del doppio: [i falsi allarmi si diradano in fretta, il
ritardo cresce piano]{.pt-matita}. È l'andamento previsto dalla teoria, secondo
cui il ritardo cresce come il logaritmo del tempo medio fra due falsi allarmi.
Il ritardo misurato è proprio quello del caso peggiore, perché ogni flusso parte
con la somma a zero. La teoria, però, descrive il comportamento a soglie molto
alte: applicata alla lettera a questi numeri, la sua formula dà un ritardo
minimo più lungo di quello misurato.

Quale soglia scegliere non lo dice la statistica. Lo decide il confronto fra il
costo di un falso allarme (una persona svegliata di notte, un modello ritirato
senza motivo) e il costo di una settimana in più con un modello peggiorato.

## Rispondere al drift

Una spia che si accende non è ancora una decisione. La risposta al drift si
organizza come una piramide, la cui forma esprime due fatti insieme. Il primo è
che, salendo, l'intervento diventa più drastico, cioè più invasivo (non più
lento), perché tocca sempre più a fondo il servizio in funzione. Il secondo è
che, salendo, la piramide si stringe, perché i casi che arrivano fin lassù sono
pochi. La regola fondamentale è che la risposta sia *proporzionata* alla prova:
[la maggior parte degli allarmi non deve arrivare in cima]{.pt-matita}.

Alla base c'è l’allarme: automatico, quasi senza costi, e tanto frequente quanto
lo consente una buona soglia. Al livello superiore c'è l’indagine: una persona
guarda *quale* *feature* è cambiata e cerca di capire se si tratta di un falso
segnale (un sensore rotto, un bug nella *pipeline* dei dati: casi più frequenti
di un vero mutamento del mondo), di un covariate shift benigno o dell'inizio di
un concept shift. Solo se l'indagine conferma un degrado reale si sale al
**retraining**, cioè al riaddestramento su dati recenti. In cima, riservato
alle emergenze, sta il **rollback**, il ritorno indietro: si rimette in servizio
il modello precedente, in pochi istanti. È possibile solo se di ogni modello si
è conservata una copia, con il suo numero di versione, e se la copia vecchia è
ancora disponibile.

`````{tab} Elementare

Sul cruscotto si accende la spia della pressione delle gomme. Prima *guardi* la
spia (l'allarme), poi ti fermi a *controllare* le gomme (l'indagine): a volte è
solo il freddo della notte. Se una gomma è consumata e non tiene più la
pressione, la *cambi* con una nuova (il retraining), e per questo ci vuole il
gommista. Se invece è a terra e devi ripartire subito, *monti la ruota di
scorta* (il rollback): è una gomma che usavi prima e che hai tenuto nel
bagagliaio, funziona, e si monta in pochi minuti. Montarla ogni volta che si
accende una spia, senza guardare, sarebbe faticoso e spesso inutile.

I quattro interventi non capitano con la stessa frequenza: le spie che si
accendono sono tante, i controlli meno, le gomme cambiate poche, e la ruota di
scorta non si monta quasi mai. Messi in ordine, dal più frequente in basso al
più raro in cima, formano una piramide, larga alla base, dove stanno le spie, e
stretta in punta, dove sta la ruota di scorta.

C'è poi una scelta di fondo su *quando* intervenire sul modello. Un'officina può
fare due cose: il tagliando a scadenza fissa (ogni diecimila chilometri, che ci
siano problemi o no) oppure l'intervento su chiamata, quando qualcosa si
guasta. Il tagliando è prevedibile e semplice, ma un guasto che si presenta il
giorno dopo resta lì fino al tagliando successivo; l'intervento su chiamata
evita il lavoro inutile, ma è affidabile solo quanto lo sono le spie. I sistemi
reali, quasi sempre, adottano entrambe le soluzioni.

Resta infine una trappola, che riguarda il riaddestramento automatico. Un
modello che decide che cosa mostrare alle persone decide, così facendo, anche
che cosa potranno mai cliccare; un sistema che nega un prestito a un cliente
non saprà mai se quel cliente avrebbe restituito i soldi. I dati di domani,
cioè, sono in parte una conseguenza delle scelte che il modello fa oggi.
Riaddestrarlo su quei dati non lo corregge: gli restituisce le sue stesse
convinzioni come se fossero fatti, e a ogni ciclo le rafforza. Succede come con
un microfono puntato verso il proprio altoparlante, che prima o poi fischia.
Per questo, anche nei sistemi più automatici, oltre una certa soglia decide una
persona, e i dati per il riaddestramento si cercano dove il modello in servizio
non ha influito.

`````

`````{tab} Superiore

Per decidere *quando* riaddestrare esistono due strategie
{cite}`shankar2022operationalizing`:

- **Retraining periodico**: si riaddestra a cadenza fissa (giornaliera,
  settimanale) su una finestra scorrevole di dati recenti. È semplice,
  prevedibile e facile da automatizzare, ed è la scelta predefinita di molti
  team. Gli svantaggi sono il lavoro sprecato quando nulla è cambiato e, quando
  qualcosa cambia in fretta, un ritardo che può arrivare all'intero intervallo.
- **Retraining innescato** (*triggered*): si riaddestra *quando* un indicatore
  del monitoraggio supera una soglia. La strategia interviene solo quando
  serve, ma dipende interamente dalla qualità degli allarmi.

Il punto delicato è l’automazione del retraining, a cui tende ogni *pipeline*
MLOps, ma che nasconde una trappola già incontrata: il feedback loop. Se le
predizioni del modello contribuiscono a generare i dati futuri (un sistema di
credito che nega un prestito ad alcuni clienti non vedrà mai come quei clienti
si sarebbero comportati, un sistema di raccomandazione raccoglie clic solo su
ciò che ha deciso di mostrare), riaddestrare *automaticamente* su quei dati non
corregge il modello, ma tende ad amplificarne i bias e a consolidarli a ogni
ciclo {cite}`huyen2022designing`.

Un meccanismo affine, in cui il modello non veniva riaddestrato sui propri
esiti, trasse in inganno Google Flu Trends. Fra le cause dei suoi errori
Lazer e colleghi indicano le modifiche che Google apportava al motore di
ricerca (i suggerimenti di ricerca, le diagnosi proposte accanto ai sintomi),
che cambiavano il processo stesso da cui nascevano i dati letti dal modello
{cite}`lazer2014parable`.

Quando le predizioni influenzano i dati futuri, un *retraining loop* senza
sorveglianza umana è un sistema a retroazione positiva, in cui ogni ciclo può
amplificare l'errore del ciclo precedente. Per questo anche le *pipeline* più
automatizzate tengono una persona *nell'anello* ai livelli alti della piramide,
e valutano ogni modello candidato al retraining su dati freschi, possibilmente
non contaminati dalle scelte del modello in servizio. Il caso limite, in cui il
feedback loop non è un incidente ma la struttura stessa del problema, si è già
incontrato nel {doc}`capitolo sui sistemi di
raccomandazione </SistemiRaccomandazione/overview>`: lì il modello decide che
cosa l'utente può vedere, e quindi che cosa potrà mai cliccare.

`````

## Rilasciare senza rompere

Supponiamo che l'indagine abbia confermato l'allarme e che il retraining abbia
prodotto un modello nuovo, che sui dati di test sembra migliore. Resta il passo
più rischioso: sostituire il modello in servizio con quello nuovo. Un modello
che va benissimo in laboratorio può comportarsi molto male davanti agli utenti
veri, perché incontra richieste mai viste, ha tempi di risposta diversi o
produce effetti che nessuna prova a tavolino riesce a cogliere. Sostituirlo di
colpo per tutti gli utenti è una scommessa che non conviene mai fare. I tre modi
per introdurlo in sicurezza sono quelli già nominati nella {doc}`sezione sul
servire un modello </MLOps/deployment-e-serving>`, e non rispondono alla stessa
domanda.

`````{tab} Elementare

Hai inventato un piatto nuovo per il tuo ristorante. Non lo metti nel menù per
tutti in una volta, perché se qualcosa non va hai rovinato la serata a duecento
clienti. Procedi con più prudenza, e hai tre modi per farlo.

Il primo modo è cucinarlo in parallelo senza servirlo: il cuoco lo prepara
insieme al piatto vecchio, tu lo assaggi in cucina e al tavolo arriva ancora il
vecchio. Nessun cliente corre rischi. Questo modo si chiama *shadow*, cioè «in
ombra».

Il secondo modo è farlo assaggiare a pochi tavoli. Lo servi a due tavoli su
cento e osservi le reazioni dei clienti: se funziona allarghi a dieci tavoli,
poi a cinquanta, poi a tutti; se i clienti storcono il naso, lo ritiri, e
non hai fatto danni. È il *canary*, dal canarino che i minatori portavano con
sé sottoterra: se c'era del gas, era il primo ad accorgersene. Che cosa voglia
dire «se funziona» lo decidi prima di servirlo, non guardando le facce. Due
tavoli su cento, però, ti dicono se il piatto è immangiabile, non se è un po’
meno buono del vecchio: per accorgerti di questo servirebbero moltissime
serate.

Il terzo modo è dividere la sala in due metà: nella stessa serata servi il
piatto vecchio a una metà e quello nuovo all'altra, e a fine serata conti chi
ha lasciato il piatto pulito. Chi va in quale metà lo decide il cameriere
tirando a sorte, altrimenti finiresti per confrontare i tavoli vicino alla
finestra con quelli vicino alla cucina. E se il piatto nuovo torna indietro sei
volte su cento invece di sette, una serata sola non basta a distinguere sei da
sette. Questo è il test *A/B*.

Resta da capire *quando* usare ciascun modo. I primi due rispondono soprattutto
alla domanda «il piatto nuovo fa danni?»: l'ombra si usa quando non ci si fida
affatto, i pochi tavoli quando ci si fida abbastanza da servirlo, ma si vuole
poter tornare indietro subito. Il terzo risponde a un'altra domanda, «il piatto
nuovo è *migliore*?». Quando la risposta si può ottenere soltanto servendo
davvero il piatto, è l'unico modo che può darla: il piatto in ombra non lo
assaggia nessun cliente, quindi non si sa niente di chi l'avrebbe finito.

Quando invece il giudizio non richiede il cliente (lo chef assaggia in cucina e
dice se il piatto è cotto al punto giusto), anche l'ombra risponde a questa
domanda, e con meno serate. In ombra, infatti, il piatto vecchio e quello nuovo
si preparano per le stesse comande, quindi ogni comanda fornisce un giudizio su
tutti e due i piatti invece che su uno solo.

I due piatti si confrontano comanda per comanda, contando soltanto le comande in
cui uno è venuto bene e l'altro no. Una comanda difficile, in cui vengono male
tutti e due i piatti, non conta né per l'uno né per l'altro, e lo stesso vale
per una comanda facile, in cui vengono bene tutti e due. Restano le comande in
cui i due piatti si sono davvero distinti, ed è su quelle che si decide.

[Di solito i
tre modi si usano tutti, uno dopo l'altro, in quest'ordine]{.pt-matita}.

`````

`````{tab} Superiore

Le tre tecniche, in ordine crescente di esposizione degli utenti, sono le
seguenti {cite}`huyen2022designing`.

- **Shadow deployment**: il modello nuovo riceve *tutto* il traffico reale e
  produce le sue predizioni in parallelo, ma le sue risposte non vengono mai
  servite all'utente; si registrano e si confrontano offline con quelle del
  modello in servizio. Il rischio per l'utente è quasi nullo, purché il modello
  ombra non rallenti quello in servizio. Gli svantaggi sono il calcolo doppio e
  l'impossibilità di misurare gli effetti sul comportamento reale, perché
  nessuno *agisce* sulle predizioni ombra. Inoltre il modello ombra non deve
  scrivere niente, perché una risposta che cambia lo stato del sistema (un
  ordine, una mail) non si può eseguire due volte.

  Quando però la qualità si giudica senza servire la risposta (un'etichetta che
  arriva dopo, un controllo offline), l'ombra fornisce un confronto appaiato: i
  due modelli rispondono alle stesse richieste, la variabilità fra una
  richiesta e l'altra si elide, e si decide con il test di McNemar sulle sole
  discordanze {cite}`mcnemar1947note`
  ({doc}`probabilità e statistica </Matematica/probabilita-statistica>`), nella
  sua versione esatta quando le discordanze sono poche. A parità di richieste in
  arrivo, $N$, l'ombra ha due vantaggi su un A/B. Il primo è che usa tutte le
  richieste per giudicare entrambi i modelli, mentre un A/B le ripartisce fra
  due gruppi. Indicando con $p_A$ e $p_B$ le accuratezze e con
  $e_A, e_B \in \{0, 1\}$ gli esiti dei due modelli sulla stessa richiesta (1 se
  giusto), la varianza della differenza stimata vale

  $$
  \frac{p_A(1-p_A) + p_B(1-p_B) - 2\operatorname{Cov}(e_A, e_B)}{N}
  \quad\text{contro}\quad
  \frac{2\,[p_A(1-p_A) + p_B(1-p_B)]}{N},
  $$

  e la prima è la metà della seconda già a covarianza nulla. Il secondo
  vantaggio viene dalla covarianza: i due modelli tendono a sbagliare sulle
  stesse richieste, quindi la covarianza è positiva e la varianza dell'ombra si
  riduce ancora.
- **Canary release**: il modello nuovo risponde davvero, ma solo a una piccola
  quota del traffico (l’1%, il 5%). Si sorvegliano le metriche sulla quota
  canary e, se restano entro i limiti, si aumenta gradualmente la quota fino al
  100%; al primo segnale negativo si torna indietro (*rollback*), dopo aver
  esposto pochi utenti. Il criterio «restano entro i limiti» va fissato prima,
  come regola: per esempio errori e $p_{99}$ entro il 10% del modello in
  servizio per un'ora, a ogni aumento di quota. Un'alternativa al canary è il
  rilascio *blue/green*, che mantiene due ambienti completi e sposta tutto il
  traffico in un colpo solo, con un ritorno istantaneo al modello vecchio, ma
  richiede una capacità doppia.
- **A/B test**: due gruppi di utenti, assegnati a caso, ricevono
  contemporaneamente il modello A (vecchio) e il modello B (nuovo). Si
  confronta una metrica di business su un orizzonte di tempo definito e si
  decide con un test statistico, verificando che una differenza così grande
  sarebbe improbabile se i due modelli fossero uguali. La numerosità dei gruppi
  si fissa *prima*: per due proporzioni $p_A$, $p_B$, a livello $\alpha$ e con
  potenza $1-\beta$, servono

  $$
  n \approx \frac{(z_{1-\alpha/2}+z_{1-\beta})^2\,[p_A(1-p_A)+p_B(1-p_B)]}{(p_A-p_B)^2}
  $$

  utenti per gruppo, dove $z_q$ è il quantile $q$ della normale standard. Per
  distinguere $0{,}07$ da $0{,}06$ con $\alpha=0{,}05$ e potenza $0{,}8$ ne
  servono circa $9\,500$ per gruppo. La differenza minima da rilevare compare
  al quadrato nel denominatore, quindi dimezzarla quadruplica il campione. Il
  test si esegue una volta sola: chi controlla il $p$ ogni giorno e si ferma al
  primo $p<0{,}05$ esegue molti test invece di uno, e su due modelli identici
  dichiara un vincitore molto più spesso di una volta su venti. Se si vuole
  controllare l'esperimento mentre è in corso, si usano disegni sequenziali,
  che ripartiscono $\alpha$ fra i controlli successivi. L'A/B test è lo
  strumento per rispondere alla domanda *«il nuovo è davvero meglio?»*, mentre
  shadow e canary rispondono prima di tutto a *«il nuovo è sicuro da servire?»*
  (l'ombra, dove le etichette arrivano senza servire la risposta, misura anche
  la qualità).

Lo stesso calcolo, ripetuto per due gruppi di numerosità diversa, spiega perché
il canary non basta a giudicare la qualità. Per rilevare un tasso d'errore che
raddoppia dal 2% al 4%, con $\alpha = 0{,}05$ e potenza $0{,}8$, servono circa
$760$ richieste nel gruppo canary (il gruppo di controllo, novantanove volte più
grande, non pesa quasi più sulla varianza); con una quota dell'1% sono circa
settantacinquemila richieste in tutto. Alle quote a cui lavora, quindi, il
canary vede i guasti grossolani (errori, latenza, crash), ma non una piccola
regressione di qualità, che resta compito dell'A/B test.

[Le tre tecniche non sono alternative ma un percorso]{.pt-matita}: shadow per
verificare che non si rompa nulla, canary per limitare l'esposizione, A/B per
decidere con rigore se promuovere il modello nuovo. Tutte presuppongono che il
modello sia versionato, in modo che il *rollback* al precedente sia sempre
un'operazione istantanea.

`````

Con il rilascio l'anello si chiude e ricomincia. Il monitoraggio, accorgendosi
del drift, fa ripartire il ciclo dall'inizio (indagine, retraining, rilascio
graduale). Un modello in produzione è quindi un processo da mantenere attivo:
le interviste di Shankar e colleghi descrivono il lavoro come un anello
continuo di raccolta dei dati, sperimentazione, valutazione e sorveglianza
{cite}`shankar2022operationalizing`. Il monitoraggio è il controllo quotidiano
che quel processo richiede, finché il modello resta in servizio.

`````{tab} Elementare
```{admonition} Da ricordare
:class: important
- Un modello che si guasta non fa rumore: continua a rispondere con la
  prontezza di sempre, e nessun messaggio di errore segnala che le sue risposte
  stanno diventando, poco alla volta, sbagliate. Il monitoraggio sostituisce il
  fischio che manca.
- Si guarda un cruscotto a tre quadranti, ciascuno con la sua domanda. Il
  servizio è attivo e risponde in fretta? Che tipo di richieste stanno
  arrivando, e che risposte sta dando il modello? Infine, la domanda più
  importante e più lenta: il modello aveva ragione? A quest'ultima si risponde
  solo quando arriva la risposta giusta, che spesso arriva con settimane di
  ritardo e a volte non arriva mai.
- Per accorgersi che il mondo è cambiato si usa un classificatore, il
  detective, che funziona come il metal detector dell'aeroporto: prova a
  distinguere i dati di ieri da quelli di oggi. Se ci riesce, qualcosa è
  cambiato; se tira a indovinare, il cambiamento non lo vede, ma questa è una
  rassicurazione, non una prova. Va tarato con cura: se è troppo sensibile
  suona per tutti, e dopo il decimo falso allarme nessuno gli dà più retta.
- Il detective dice *che* qualcosa è cambiato, non *che cosa* né *se è grave*.
  Soprattutto, non vede il caso peggiore, quello in cui le richieste sembrano
  identiche a quelle di ieri ma è cambiata la risposta giusta.
- Lo scarto più grande fra le due curve (il KS) non vede quanto lontano si
  spostano i dati: pochi clienti spostati molto lo lasciano quasi invariato,
  mentre la distanza di Wasserstein, cioè la strada da percorrere, se ne
  accorge. Quando arrivano le risposte vere, nel credito si guarda il Gini, pari
  a due volte l'AUC meno uno: ha lo stesso nome e lo stesso autore dell'indice
  degli alberi, ma un altro scopo.
- Per sapere *quando* qualcosa è cambiato si tiene un registro: ogni sera si
  aggiunge al totale la differenza fra l'errore e il livello normale, diminuita
  di un margine pari a metà del peggioramento da cogliere, e il totale non
  scende mai sotto zero. Una sera storta si riassorbe, mentre un peggioramento
  piccolo e costante si accumula finché l'allarme suona, e la sera successiva
  all'ultimo zero è la stima più verosimile dell'inizio del cambiamento. Alzare
  la soglia rende i falsi allarmi molto più rari e allunga il ritardo molto
  meno (nella simulazione, falsi allarmi quasi dieci volte più rari per un
  ritardo poco più che doppio), purché le sere normali siano come si crede e
  ognuna sia indipendente dalle altre. Il registro guarda in un verso solo: per
  l'altro se ne tiene un secondo.
- Quando l'allarme suona, si risponde per gradi, come con la spia delle gomme:
  prima si guarda, poi si controlla, poi, se serve, si riaddestra, e solo in
  emergenza si torna al modello vecchio. Rispondere sempre con l'intervento più
  drastico è come montare la ruota di scorta ogni volta che si accende una
  spia.
- Riaddestrare in automatico su dati che il modello stesso ha contribuito a
  produrre non lo corregge, ma ne amplifica gli errori a ogni ciclo. Servono
  una persona nell'anello e dati freschi.
- Un modello nuovo non si attiva per tutti in una volta: prima lo si prova in
  ombra, poi a pochi tavoli (che rivelano un piatto immangiabile, non uno un po’
  meno buono), poi metà sala contro metà sala, divise a sorte.
```
`````

`````{tab} Superiore
```{admonition} Da ricordare
:class: important
- Si misura su tre livelli, dal più rapido al più prezioso: (1) salute del
  servizio (latenza, errori, uptime), (2) proprietà statistiche di input e
  output (distribuzioni, tasso di ciascuna classe predetta), (3) qualità vera,
  che richiede le etichette e soffre del loro ritardo (*label delay*: arrivano
  tardi o mai {cite}`huyen2022designing`).
- I proxy statistici del livello 2 possono accendersi *prima* che il degrado
  sia misurabile con le etichette vere, ma solo se cambia $P(\mathbf{x})$: un
  *concept shift* puro li lascia spenti.
- Il detective della sezione «Quando i dati cambiano» diventa una sorveglianza
  continua attraverso tre scelte operative: le finestre (di riferimento e
  corrente scorrevole), la soglia sull'AUC (che stabilisce quale scostamento
  passa inosservato, non il tasso di falsi allarmi) e i test per *feature*, che
  localizzano il drift: Kolmogorov–Smirnov sulle colonne numeriche e, sulle
  categoriche, a cui il KS non si applica, il PSI o un chi quadro. Poiché è
  addestrato sui soli ingressi, il detective rileva un cambiamento della
  marginale $P(\mathbf{x})$: il covariate shift lo fa suonare, il label shift
  lo sposta tanto meno quanto più piccolo è il cambiamento delle quote (un
  passaggio dall'1% al 10% non basta a farlo suonare), e del *concept shift*
  puro non vede niente.
- L'allarme si fonda sull’ampiezza dello scostamento, non sul $p$-value: con le
  numerosità di produzione il KS rifiuta anche su differenze che il modello
  quasi non avverte. Anche le ampiezze, però, dipendono dalla numerosità: il
  PSI, in assenza di deriva, vale in media $(B-1)(1/n_r + 1/n_c)$, e le sue
  soglie convenzionali (0,1 e 0,25) vanno ritarate sulle finestre
  {cite}`yurdakul2020statistical`. Il test per colonna è necessario ma non
  sufficiente, per due ragioni: uno shift che riguarda soltanto la struttura
  congiunta lascia intatte tutte le marginali, e uno shift diffuso le sposta
  tutte di pochissimo, ciascuna sotto la propria soglia, mentre l'indicatore
  globale, che le considera insieme, suona.
- $W_1 = \int \lvert F - G \rvert$ integra la differenza che il KS massimizza:
  è sensibile alle code, non è limitata superiormente, e va normalizzata per
  confrontare colonne diverse. La deriva delle prestazioni si misura per
  sottopopolazione con l'AUC, il KS fra le classi e il Gini
  $= 2\,\mathrm{AUC} - 1$, l'accuracy ratio della curva CAP.
- Per il *quando*, la CUSUM di Page accumula il logaritmo del rapporto di
  verosimiglianza (qui a meno di un fattore di scala), $S_t = \max(0, S_{t-1} +
  x_t - \mu_0 - k)$ con $k = \delta/2$ nel caso gaussiano. La soglia regola il
  compromesso fra $\mathrm{ARL}_0$, esponenziale in $h$, e il ritardo, lineare
  in $h$; la regola è ottima nel caso peggiore (Lorden, Moustakides) purché
  $\mu_0$, $\sigma$ e $\delta$ siano corretti e le osservazioni indipendenti.
  Il giorno dopo l'ultimo zero prima dell'allarme stima l'istante del cambio;
  la regola vede un verso solo, e per l'altro se ne usa una seconda, speculare.
- La risposta è una piramide proporzionata: allarme → indagine → retraining →
  rollback. Il retraining può essere periodico (a cadenza fissa) o innescato
  (al superamento di una soglia), e i sistemi reali adottano entrambe le
  strategie.
- Il retraining automatico su dati generati dal modello stesso amplifica i
  bias del feedback loop invece di correggerli: servono una persona
  nell'anello e dati freschi, non contaminati dalle scelte del modello
  {cite}`huyen2022designing`.
- Un modello nuovo si introduce per gradi: shadow (risponde in parallelo, ma le
  sue risposte non vengono servite), canary (una piccola quota di traffico, con
  regole di promozione scritte prima; vede i guasti grossolani, non una piccola
  regressione di qualità) e A/B test (confronto statistico con la numerosità
  fissata prima), tutti fondati sul versionamento del modello, che rende
  immediato il rollback.
```
`````
