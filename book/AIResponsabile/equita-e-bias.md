---
titolo_ricerca: "Bias algoritmico: equità nei modelli di machine learning"
descrizione: "Da dove entra il bias in un modello, come si misura l'equità fra
  gruppi, perché le metriche entrano in conflitto e dove si può intervenire per
  attenuarlo."
---
# Equità e bias algoritmico

Nel 2018 un'inchiesta di Reuters rivelò che Amazon, all'inizio dell'anno
precedente, aveva abbandonato senza annunciarlo uno strumento sperimentale per
la selezione del personale {cite}`dastin2018amazon`. L'idea sembrava
promettente: addestrare un modello sui curriculum ricevuti negli ultimi dieci
anni, perché imparasse a riconoscere i candidati «bravi», quelli che in
passato erano stati assunti. Il modello imparò esattamente ciò che gli era stato
chiesto. Poiché in quei dieci anni l'azienda aveva assunto soprattutto uomini,
il sistema dedusse che *essere uomo* fosse un buon indizio. Penalizzava
i curriculum che contenevano la parola «women's», cioè «femminile»,
come nella riga «capitana del circolo femminile di scacchi», e assegnava un
punteggio più basso a chi aveva studiato in due college per sole donne.
Nessuno aveva scritto nel programma una regola contro le donne: il modello
l'aveva *appresa* dalle assunzioni passate dell'azienda, e la applicava ai
candidati futuri come se fosse una previsione.

Nel contesto dell'equità la parola **bias** significa *pregiudizio*: è il
trattamento sistematicamente peggiore che, come nella storia di Amazon, viene
riservato a un gruppo di persone.

La stessa parola è già comparsa con altri due significati, da tenere distinti
da questo. Il primo è il bias del neurone, il termine $b$ che nel
{doc}`capitolo sulle reti neurali </RetiNeurali/overview>` si aggiunge alla
somma pesata degli ingressi e sposta la soglia. Il secondo è il bias del
compromesso bias-varianza, l'errore sistematico di un modello troppo semplice,
descritto nella {doc}`sezione su overfitting e validazione
</MachineLearning/overfitting-validazione>`. Quest'ultimo è abbastanza vicino
da creare confusione, ma indica un'altra cosa: un modello troppo semplice non
per questo discrimina, e un modello che discrimina può essere complesso quanto
si vuole.

Di solito un modello non inventa il pregiudizio: lo eredita dai dati. Per
tenerlo sotto controllo bisogna prima capire *da dove* entra, e poi *misurarlo*
con precisione, usando la tabella a quattro caselle del capitolo di Machine
Learning compilata separatamente per ciascun gruppo. Alla fine del percorso si
incontra un risultato di impossibilità: alcune richieste di equità, ciascuna
ragionevole, non possono essere soddisfatte tutte insieme.

## Da dove entra il bias

Il pregiudizio algoritmico quasi mai nasce dal codice, che di per sé non ha
preferenze per nessuno. Nasce prima, nei dati e nelle scelte con cui sono stati
raccolti ed etichettati. Etichettare un esempio vuol dire scrivergli accanto la
risposta che il modello deve imparare a dare («questo candidato era bravo»,
«questa persona ha commesso un reato»).

```{figure} ../figures/bias-nei-modelli.svg
:name: fig-ciclo-del-bias
:alt: "Catena che si chiude ad anello: i dati storici, che portano già le disparità del passato, entrano nel modello, che le amplifica; il modello produce decisioni che riproducono la disparità nel mondo; e quelle decisioni diventano i dati storici dell'iterazione successiva."
:width: 92%

Il bias non si ferma dopo aver attraversato il modello, ma torna all'inizio:
le decisioni di oggi diventano i dati di domani, e l'iterazione successiva
parte da una disparità un po’ più marcata.
```

La freccia di ritorno in {numref}`fig-ciclo-del-bias` spiega perché il
problema non si risolve una volta per tutte. Un sistema che seleziona i
candidati produce, con le sue scelte, i dati su cui si addestreranno i
sistemi futuri. Se ha escluso un gruppo, ad esempio, il prossimo addestramento
troverà in quel gruppo meno persone assunte e con buoni risultati, e il nuovo
modello diffiderà di quel gruppo ancora di più. La sua diffidenza sarà
coerente con i dati, ma non con le persone, che non hanno avuto l'occasione di
dimostrare il contrario. Gli studi su questo argomento, come la rassegna di
Mehrabi e colleghi {cite}`mehrabi2021survey`, distinguono alcune sorgenti
ricorrenti del bias.

`````{tab} Elementare

Un apprendista impara il mestiere osservando *solo* le decisioni che i
suoi capi hanno preso in passato, senza mai chiedersi se fossero giuste.
Erediterà così la loro bravura, ma anche le loro storture. Con i dati succede
la stessa cosa, e le storture possono entrare da quattro porte.

- Il passato è ingiusto. Se per anni i prestiti sono stati concessi
  soprattutto agli abitanti di certi quartieri, un modello addestrato su quei
  dati imparerà a dire di sì a loro e di no a tutti gli altri; e non perché
  gli altri siano meno affidabili, ma perché *storicamente* hanno avuto meno
  occasioni.
- Il campione non rappresenta tutti. Se le foto con cui si addestra un sistema
  di riconoscimento dei volti ritraggono per lo più persone dalla pelle
  chiara, il sistema funzionerà peggio con tutte le altre, che non ha quasi
  mai visto. E se anche le foto con cui lo si mette alla prova sono fatte
  così, nessuno se ne accorgerà.
- Le etichette sono distorte. Spesso la «risposta giusta» che il modello deve
  imparare è un'approssimazione imperfetta della verità: «è stato arrestato» al
  posto di «ha commesso un reato». Ma un arresto dipende anche da *dove* la
  polizia controlla di più, e da *chi* controlla.
- Il modello si morde la coda. Se un sistema manda più pattuglie in un
  quartiere, lì si registreranno più reati, e questi convinceranno il sistema
  a mandarne ancora di più. In questo modo il pregiudizio si conferma da solo.

Due di queste porte si chiudono cambiando il modo in cui si raccolgono i dati:
per il campione si fotografano più volti, cercando quelli che mancavano, e le
pattuglie smettono di andare soltanto dove sono già state mandate. [Le altre
due porte non si chiudono aggiungendo altri dati dello stesso
tipo]{.pt-matita}. Mille prestiti in più presi dallo stesso passato raccontano
la stessa ingiustizia, solo con più precisione. E se l'etichetta dice
«arrestato» dove serviva «ha commesso un reato», la domanda resta sbagliata per
quante risposte si raccolgano, finché non si trova un altro modo di misurare
ciò che interessa.

Lo si riassume con un motto, *bias in, bias out*: un modello costruito senza
errori, se è addestrato su dati distorti, produce risultati distorti.

`````

`````{tab} Superiore

Distinguere le sorgenti del bias serve perché ciascuna richiede un rimedio
diverso. Le quattro che seguono vengono dal catalogo di Mehrabi e colleghi
{cite}`mehrabi2021survey`, che ne elenca molte di più; Suresh e Guttag
{cite}`suresh2021framework` le collocano lungo il ciclo di vita del modello,
dalla raccolta dei dati alla messa in esercizio.

- **Bias storico.** I dati riflettono fedelmente un mondo già iniquo. Anche
  con un campionamento perfetto e con etichette perfette, la regolarità che il
  modello apprende *è* la disuguaglianza stessa. Per questo nessuna quantità
  di dati aggiuntivi la corregge: la disuguaglianza è il fenomeno che i dati
  descrivono, non un errore nella loro misura.
- **Bias di rappresentazione (campionamento).** La distribuzione dei dati di
  addestramento $P_{\text{train}}$ differisce da quella della popolazione
  bersaglio $P_{\text{test}}$, e in particolare sottorappresenta alcuni gruppi.
  L'esempio citato più spesso è *Gender Shades*, lo studio raccontato
  nell’{doc}`apertura del capitolo </AIResponsabile/overview>`. Gli archivi più
  usati per valutare i sistemi di analisi dei volti contengono pochi volti
  scuri: nei due esaminati, i soggetti dalla pelle chiara sono il $79{,}6\%$ e
  l’$86{,}2\%$. Nei sistemi commerciali, che non dichiarano i propri dati di
  addestramento, l'errore sui volti dalla pelle scura è molto più alto che su
  quelli dalla pelle chiara. Lo studio misura lo sbilanciamento dei dati di
  valutazione; che la disparità derivi dal campione di addestramento è
  plausibile, ma non dimostrato.
- **Bias di misura (etichette).** L'etichetta osservata è un *proxy*, cioè
  una grandezza misurabile che sostituisce il costrutto d'interesse: si
  registra l’«arresto» al posto del «reato», il «voto del manager» al posto
  del «rendimento». Se il proxy è più rumoroso o più severo per un gruppo, il
  bias entra attraverso le etichette prima ancora di arrivare al modello.
- **Bias di feedback (loop).** Le decisioni del modello modificano i dati
  futuri su cui verrà addestrato il modello successivo. Un caso studiato è
  quello della *polizia predittiva*. Lum e Isaac {cite}`lum2016predict`
  simulano che cosa succederebbe applicando un algoritmo di previsione ai reati
  di droga registrati a Oakland. Trovano che l'algoritmo concentrerebbe i
  controlli soprattutto nei quartieri poveri e non bianchi, e che colpirebbe i
  neri a un tasso circa doppio di quello dei bianchi, benché l'uso di droga
  stimato sia simile nei due gruppi. Ensign e colleghi
  {cite}`ensign2018runaway` mostrano come il ciclo si chiuda su sé stesso: più
  controlli dove il modello prevede reati $\Rightarrow$ più reati *registrati*
  in quei luoghi $\Rightarrow$ previsioni ancora più concentrate. Il segnale si
  rinforza da solo, indipendentemente dal tasso reale.

Dal punto di vista operativo la distinzione è netta. Il bias di
rappresentazione e quello di feedback si affrontano intervenendo sulla
raccolta: si aggiungono esempi del gruppo sottorappresentato, e si fa in modo
che la raccolta non dipenda dalle decisioni del modello. [Il bias storico
non si corregge con altri dati dello stesso tipo]{.pt-matita}, perché
la disuguaglianza è il fenomeno stesso. Il bias di misura si corregge soltanto
cambiando la grandezza misurata, oppure modellandone la distorsione
{cite}`fogliato2020fairness`: per farlo serve una misura indipendente
dall'etichetta distorta, e non sempre ne esiste una.

`````

### Una scheda tecnica per ogni dataset

Le quattro sorgenti di bias diventano visibili solo se qualcuno ha
descritto per iscritto come i dati sono stati prodotti. Per questo Timnit
Gebru e colleghi {cite}`gebru2021datasheets` hanno proposto di accompagnare
ogni dataset con una **scheda tecnica** (*datasheet*), simile a quella che in
elettronica accompagna ogni componente. Margaret Mitchell e colleghi
{cite}`mitchell2019model` hanno proposto la stessa cosa per i modelli, con le
*model card*.

`````{tab} Elementare

Ogni transistor in commercio è accompagnato da un foglio che dice a che cosa
serve, come è stato collaudato, in quali condizioni funziona e in quali no. Un
dataset determina il comportamento di un modello molto più di quanto un
transistor determini quello di un circuito, eppure di solito arriva
soltanto con un nome e con un indirizzo da cui scaricarlo.

La scheda tecnica di un dataset è un elenco di domande a cui chi lo costruisce
risponde per iscritto: perché è stato fatto e da chi; che cosa contiene, chi
manca e chi è presente con pochi esempi; come sono stati raccolti i dati, chi
ha messo le etichette e che cosa misurano; per quali usi va bene e per quali
no; chi lo distribuisce e chi lo aggiornerà. Per un dataset di testi, scritti
o parlati, si aggiunge in quale lingua o dialetto sono, e chi li ha prodotti,
trascritti e selezionati.

Ogni domanda sorveglia una delle porte. Quella su chi è presente con pochi
esempi riguarda la porta del campione, quella su che cosa misura l'etichetta
la porta delle etichette. Le risposte sugli usi da evitare mettono per
iscritto dove il passato contenuto nei dati farebbe danni: uno storico di
assunzioni decise da capi di parte non va usato per scegliere chi assumere. La
domanda su chi aggiornerà il dataset, infine, sorveglia il ciclo che si
richiude su sé stesso.

Chi legge la scheda usa quelle risposte per decidere se il dataset è adatto al
suo scopo. Lo studio *Gender Shades* {cite}`buolamwini2018gender` scoprì che
due archivi molto usati per mettere alla prova i sistemi di analisi dei volti
contenevano pochi volti scuri: è la risposta che la domanda su chi è
presente con pochi esempi avrebbe messo in evidenza fin dall'inizio.

Lo stesso vale per un modello. La sua scheda dice a che cosa serve e,
soprattutto, quanto sbaglia gruppo per gruppo, e non solo in media, perché
una media alta può nascondere un gruppo su cui il modello tira a indovinare.

Le schede, però, non correggono niente: rendono visibili i problemi. Non si
possono compilare in automatico, perché il loro scopo è far riflettere chi le
scrive; non garantiscono che i dati siano giusti; e richiedono tempo e impegno.
Il regolamento europeo sull'intelligenza artificiale, l'AI Act, le ha rese in
parte obbligatorie: per i sistemi ad alto rischio chiede di documentare, dove è
pertinente, da dove provengono i dati e come sono stati preparati, e il testo
italiano del regolamento chiama questi documenti «schede tecniche».

`````

`````{tab} Superiore

Il *datasheet* di Gebru e colleghi {cite}`gebru2021datasheets` è organizzato
in sette gruppi di domande, uno per ciascuna fase della vita del dataset:
*Motivation* (scopo, autori, finanziatori), *Composition* (che cosa
rappresentano le istanze, se il dataset identifica sottopopolazioni e con
quale distribuzione, se contiene dati riservati), *Collection Process* (come è
stato acquisito ogni dato, con quale campionamento, con quale revisione
etica), *Preprocessing, cleaning, labeling* (e se il dato grezzo è stato
conservato), *Uses* (usi già fatti e usi da evitare), *Distribution* e
*Maintenance*.

I destinatari sono due: chi crea il dataset, al quale la compilazione impone
di riflettere su ipotesi e rischi, e chi lo usa, al quale la scheda fornisce
gli elementi per decidere. Le quattro sorgenti di bias (storico, di
rappresentazione, di misura, di feedback) non compaiono come classificazione
nel lavoro di Gebru e colleghi, ma si ritrovano nelle domande del datasheet:
il bias di rappresentazione nella composizione, quello di misura nella
raccolta e nell'etichettatura, quello storico negli usi da evitare, quello di
feedback nella manutenzione.

Gli autori escludono esplicitamente la compilazione automatica. Avvertono
inoltre che la scheda, da sola, non risolve il problema dei danni e dei bias,
e che compilarla richiede impegno.

Le *model card* {cite}`mitchell2019model` fanno lo stesso per i modelli: ne
descrivono l'uso previsto, i fattori, le metriche, i dati di valutazione e di
addestramento, le considerazioni etiche e le avvertenze. Chiedono anche analisi
quantitative *disaggregate* secondo i fattori rilevanti, per esempio età,
genere e tipo di pelle nella scala di Fitzpatrick per i modelli di visione che
riguardano persone. Per il linguaggio, i *data statement* di Bender e Friedman
{cite}`bender2018data` aggiungono la varietà linguistica e le informazioni su
chi ha prodotto, annotato e curato i dati.

Per i sistemi ad alto rischio il regolamento europeo {cite}`euaiact2024`
richiede pratiche di governance dei dati che riguardano, fra l'altro, i
processi di raccolta e l'origine dei dati, e le operazioni di preparazione
(articolo 10, paragrafo 2, lettere b e c). Nella documentazione tecnica
(allegato IV, punto 2, lettera d) chiede inoltre, ove pertinente, i requisiti
sui dati in forma di schede tecniche (*datasheets*), che descrivono le
metodologie di addestramento e i dataset usati. Il quadro complessivo è
descritto nella sezione sulla
{doc}`governance </AIResponsabile/allineamento-e-governance>`.

`````

Un esperimento minimo mostra perché la scheda di un modello chiede i risultati
gruppo per gruppo. Il programma costruisce dati in cui un gruppo, pari a un
decimo del totale, ha la risposta legata a una colonna diversa da quella del
gruppo più numeroso. Poi addestra un solo modello su tutti i dati e ne misura
l'accuratezza, prima in media e poi per ciascun gruppo, nel secondo caso
insieme all'errore standard.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 10000
gruppo = np.where(rng.random(n) < 0.1, "B", "A")        # B è un decimo dei dati
x = rng.normal(size=(n, 2))
# nel gruppo B la stessa risposta dipende da un'altra colonna
segnale = np.where(gruppo == "A", x[:, 0], x[:, 1])
y = (segnale + 0.5 * rng.normal(size=n) > 0).astype(int)
addestra, prova = np.arange(n) < n // 2, np.arange(n) >= n // 2

modello = LogisticRegression().fit(x[addestra], y[addestra])
giusto = modello.predict(x[prova]) == y[prova]
print("quote nel dataset:", {g: round(float(np.mean(gruppo == g)), 2) for g in ("A", "B")})
print(f"accuratezza complessiva {giusto.mean():.3f}")
for g in ("A", "B"):
    esiti = giusto[gruppo[prova] == g]
    errore_std = np.sqrt(esiti.mean() * (1 - esiti.mean()) / len(esiti))
    print(f"  gruppo {g}: {esiti.mean():.3f} su {len(esiti)} persone"
          f" (errore standard {errore_std:.3f})")
print("pesi del modello sulle due colonne:", modello.coef_[0].round(2))
```

```text
quote nel dataset: {'A': 0.9, 'B': 0.1}
accuratezza complessiva 0.820
  gruppo A: 0.851 su 4494 persone (errore standard 0.005)
  gruppo B: 0.545 su 506 persone (errore standard 0.022)
pesi del modello sulle due colonne: [2.4  0.22]
```

In media il modello indovina nell’82% dei casi e sul gruppo grande
nell’85%, mentre sul gruppo piccolo si ferma al 54,5%. Quest'ultimo numero è
calcolato su 506 persone, e il suo errore standard,
$\sqrt{0{,}545 \cdot 0{,}455/506} \approx 0{,}022$, indica che l'accuratezza
vera sta con buona probabilità fra $0{,}50$ e $0{,}59$: lontana dall’85%, e
poco migliore del lancio di una moneta. L'ultima riga stampata spiega il
motivo. Il modello ha dato quasi tutto il peso alla prima colonna, quella che
determina la risposta nel gruppo grande, e quasi niente alla seconda, che la
determina nel gruppo piccolo.

[La media assomiglia al gruppo grande perché è calcolata soprattutto sui suoi
dati]{.pt-matita}. La quota di ciascun gruppo nel dataset, stampata nella prima
riga, risponde alla domanda sulla composizione che la scheda tecnica pone. Per
far comparire il 54,5%, però, serve il calcolo per gruppo, cioè sapere a quale
gruppo appartiene ciascun esempio.

## Misurare l'equità guardando i gruppi

Per parlare di equità con rigore serve un vocabolario preciso, che tenga
distinte quattro grandezze: il **gruppo** a cui una persona appartiene,
l’**esito reale** (ciò che è successo davvero), la **decisione** del
modello e il **punteggio** da cui la decisione si ricava fissando una soglia.
Punteggio e decisione sono due cose diverse: il punteggio è un numero
compreso fra zero e uno, la decisione è il sì o il no che si ottiene
confrontandolo con la soglia. La differenza sarà importante nei risultati di
impossibilità.

Con queste grandezze si contano gli errori, usando le due misure del capitolo
di Machine Learning. Le quattro caselle della tabella si chiamano `VP`, `FP`,
`FN` e `VN`: veri positivi, falsi positivi, falsi negativi e veri negativi.
Il **tasso di veri positivi** (`TPR`, dalle iniziali inglesi) è la quota dei
casi positivi che il modello riconosce,
$\text{TPR}=\text{VP}/(\text{VP}+\text{FN})$; il **tasso di falsi positivi**
(`FPR`) è la quota dei casi negativi che il modello segnala per errore,
$\text{FPR}=\text{FP}/(\text{FP}+\text{VN})$. I tassi sono frazioni comprese
fra zero e uno: $0{,}80$ significa ottanta su cento. Rispetto al capitolo di
Machine Learning cambia una sola cosa: i tassi si calcolano separatamente per
ciascun gruppo, e poi si confrontano ({numref}`fig-equita-tassi`).

```{figure} ../figures/equita-tassi.svg
:name: fig-equita-tassi
:alt: Due matrici di confusione due per due affiancate, etichettate Gruppo A e Gruppo B, con le celle VP, FP, FN, VN riempite di numeri esempio; sotto ciascuna matrice il tasso di veri positivi (TPR) e il tasso di falsi positivi (FPR), con valori diversi fra i due gruppi.
:width: 100%

Lo stesso modello e gli stessi calcoli, applicati a due gruppi. Nel Gruppo A,
delle cento persone a cui l'esito è poi capitato davvero, il modello ne aveva
individuate $80$: $80$ su $100$, cioè $0{,}80$. Nel Gruppo B ne aveva
individuate solo $60$, cioè $0{,}60$. I falsi allarmi sono $10$ su
$100$ nel primo gruppo e $30$ su $100$ nel secondo. Quando le due coppie di
numeri non coincidono, il modello sbaglia in modo diverso a seconda del
gruppo.
```

`````{tab} Elementare

Un «sì» è la previsione positiva del modello: annuncia che l'evento di cui ci
si occupa si verificherà, e non è per forza una buona notizia. Nel caso di un
prestito il «sì» vuol dire «questa persona restituirà i soldi», e quindi «te lo
concediamo»; nel software dei tribunali vuol dire «questa persona è ad alto
rischio». Allo stesso modo, «l'esito è accaduto» vuol dire che l'evento di cui
si parla è successo davvero, buono o brutto che sia, qualunque cosa avesse
previsto il modello. Sono parole neutre, scelte perché il calcolo è lo stesso
nei due casi.

La domanda «il modello è equo?» si può porre in tre modi diversi, che portano
a tre richieste distinte.

- La stessa quota di sì, detta *parità demografica*. Il modello dice «sì»
  alla stessa percentuale di persone in ogni gruppo: se approva il 40% degli
  uomini, deve approvare il 40% delle donne, indipendentemente da tutto il
  resto. Quell’«indipendentemente» va preso alla lettera, perché la richiesta
  resta soddisfatta anche se il modello sceglie i migliori fra gli uomini e
  tira a sorte fra le donne.
- Gli stessi errori per tutti, detti *equalized odds*: i due tassi di errore
  del modello devono essere uguali nei due gruppi. Sono due condizioni in una.
  Il modello deve individuare la stessa quota di persone a cui l'esito è poi
  capitato, e deve dare la stessa quota di falsi allarmi fra chi non
  c'entrava nulla. È la richiesta che la {numref}`fig-equita-tassi` mostra
  violata, perché lo stesso modello si comporta in due modi diversi. Chi teme
  soprattutto di lasciare indietro qualcuno può pretendere soltanto la prima
  delle due condizioni.
- Lo stesso significato del punteggio, detto *calibrazione*. Il punteggio è
  una previsione di probabilità, non un voto: «70» non vuol dire «bravo sette
  su dieci», ma «secondo me, fra le persone come questa, l'esito capita a
  settanta su cento». Un punteggio calibrato mantiene questa promessa, e la
  mantiene allo stesso modo per tutti: se fra gli uomini con punteggio 70
  l'esito capita al 70%, lo stesso deve valere fra le donne.

Le tre richieste sembrano dire la stessa cosa con parole diverse. In realtà
[sono richieste diverse, e spesso è impossibile metterle
d'accordo]{.pt-matita}.

`````

`````{tab} Superiore

Fissiamo la notazione. Sia $A$ l’**attributo protetto** che identifica il
gruppo (per esempio $A=a$ e $A=b$), $Y \in \{0,1\}$ l’esito reale, $\hat{Y}$ la
decisione del modello e $S \in [0,1]$ il punteggio da cui la decisione si
ottiene fissando una soglia. [Un criterio enunciato su $S$ e lo stesso
criterio enunciato su $\hat{Y}$ sono affermazioni diverse]{.pt-matita}, e la
distinzione fra i due ricorre in ciascuno dei risultati di impossibilità.

Le definizioni di equità di gruppo si organizzano attorno a tre criteri
statistici, che formano la terna proposta da Barocas, Hardt e Narayanan
{cite}`barocas2023fairness`.

**Parità demografica** (*independence*, $\hat{Y} \perp A$): la quota di esiti
positivi non dipende dal gruppo,

$$
P(\hat{Y}=1 \mid A=a) \;=\; P(\hat{Y}=1 \mid A=b).
$$

Il criterio chiede dunque un *selection rate* uguale fra i gruppi. Il suo
limite è noto: poiché ignora del tutto $Y$, è compatibile con l'assurdo di
selezionare i candidati *giusti* in un gruppo e candidati presi a *caso*
nell'altro. È però il criterio più vicino alla pratica giuridica. Il rapporto
fra le due quote di selezione, con il gruppo meno selezionato al numeratore, si
chiama *disparate impact ratio*, e nelle assunzioni statunitensi la regola dei
quattro quinti lo vuole non inferiore a $0{,}8$: sotto quella soglia le agenzie
federali lo considerano di norma un indizio di impatto sfavorevole
{cite}`eeoc1978uniform`. Si tratta di un segnale d'allarme e non di una prova,
come precisano le stesse linee guida, secondo le quali una differenza non
significativa, osservata su numeri piccoli, può non contare
{cite}`barocas2023fairness`.

**Equalized odds** (*separation*, $\hat{Y} \perp A \mid Y$), introdotto da
Hardt, Price e Srebro {cite}`hardt2016equality`: a parità di esito reale la
predizione non dipende dal gruppo,

$$
P(\hat{Y}=1 \mid Y=y,\, A=a) \;=\; P(\hat{Y}=1 \mid Y=y,\, A=b), \qquad y\in\{0,1\}.
$$

Per $y=1$ la condizione è l'uguaglianza dei TPR, per $y=0$ quella dei FPR: il
modello deve avere lo stesso tasso di veri positivi *e* lo stesso tasso di
falsi positivi in ogni gruppo. La {numref}`fig-equita-tassi` illustra una
violazione, con $\text{TPR}_a=0{,}80 \neq \text{TPR}_b=0{,}60$ e
$\text{FPR}_a=0{,}10 \neq \text{FPR}_b=0{,}30$. Una versione più debole,
detta **equal opportunity**, impone la sola uguaglianza dei TPR (la
condizione per $y=1$), ed è appropriata quando l'errore più grave è mancare
chi *meritava* l'esito positivo.

**Calibrazione per gruppo**: il punteggio è la probabilità dell'esito, e lo è
in ogni gruppo,

$$
P(Y=1 \mid S=s,\, A=a) \;=\; s \qquad \forall\, s,\ \forall\, a.
$$

Qui $s$ è il valore del punteggio, e la condizione afferma che «70» significa
settanta su cento nell'uno e nell'altro gruppo. Il criterio della terna è un
po’ più debole: la *sufficiency* ($Y \perp A \mid S$) chiede soltanto che uno
stesso valore $s$ significhi la stessa cosa in ogni gruppo, $P(Y=1 \mid S=s,\,
A=a) = P(Y=1 \mid S=s,\, A=b)$, senza pretendere che quella cosa sia $s$. Un
punteggio calibrato per gruppo soddisfa la sufficiency; il contrario non vale,
ma per passare dalla sufficiency alla calibrazione basta ritarare $S$ con una
stessa funzione per tutti i gruppi. La calibrazione è una proprietà di $S$, non
di $\hat{Y}$, e cambiare la soglia non la modifica. Sulla calibrazione si
fondano due dei tre risultati di impossibilità, quelli di Kleinberg e di
Pleiss; il primo, di Chouldechova, si fonda invece su una quarta condizione.

La quarta condizione è simile alla calibrazione ma non coincide con essa,
perché riguarda la decisione e non il punteggio: è la **parità del valore
predittivo** (*predictive parity*),

$$
P(Y=1 \mid \hat{Y}=1,\, A=a) \;=\; P(Y=1 \mid \hat{Y}=1,\, A=b),
$$

cioè l'uguaglianza fra i gruppi del valore predittivo positivo
$\text{VPP}=P(Y=1\mid\hat{Y}=1)$, che coincide con la *precision* del capitolo
di Machine Learning. È il criterio che Northpointe rivendicava in difesa di
COMPAS {cite}`dieterich2016compas`, ed è quello su cui si fonda il teorema di
Chouldechova.

`````

## I risultati di impossibilità

Ai tre criteri di gruppo (parità demografica, equalized odds, calibrazione) se
ne affianca un quarto, molto simile alla calibrazione ma diverso: quando il
modello dice sì, deve avere ragione con la stessa frequenza in ogni gruppo.
Questo criterio si chiama *parità del valore predittivo*. La differenza
rispetto alla calibrazione è sottile, ma ha conseguenze importanti. La
calibrazione riguarda il punteggio, il «70» che deve significare settanta
su cento per tutti; la parità del valore predittivo riguarda il sì e il
no che si ottengono confrontando il punteggio con una soglia. L'azienda che
produceva COMPAS rivendicava questa seconda parità, non la calibrazione.

Il conflitto fra questi criteri non è accidentale: [alcuni di essi sono
matematicamente incompatibili quando i gruppi partono da tassi di base
diversi]{.pt-matita}, cioè quando nei dati l'esito è più frequente in un gruppo
che nell'altro. Fanno eccezione alcuni casi limite, come un
predittore che non sbaglia mai.

Lo dimostrano tre risultati distinti, che non sono tre versioni dello stesso
teorema. Il risultato di Chouldechova riguarda le decisioni sì o no, e mette a
confronto la parità del valore predittivo con quella dei due tassi d'errore.
Quello di Kleinberg, Mullainathan e Raghavan riguarda i punteggi, e
mette a confronto la calibrazione con i punteggi medi ricevuti nei due gruppi.
Il terzo, di Pleiss e colleghi, fra i quali figurano due degli autori del
precedente, stabilisce che cosa resta possibile: la calibrazione insieme alla
parità di un solo tasso d'errore, calcolato sul punteggio e non sui sì e no, a
scapito dell'accuratezza. Confondere i tre risultati porta ad affermare il
falso: per esempio, che il caso COMPAS mostri un conflitto fra la calibrazione
e la parità degli errori, mentre il teorema che lo spiega non nomina nemmeno
la calibrazione.

`````{tab} Elementare

Le richieste non possono stare tutte insieme, e per vedere *perché* esiste
questo muro basta prendere due gruppi e contare. In
tutti e due i gruppi l'esito che vogliamo prevedere capita a cinquanta persone;
la differenza è che il Gruppo A è composto da cento persone e il Gruppo B da
duecento. Nel Gruppo A l'esito riguarda una persona su due, nel
Gruppo B una su quattro: sono questi i *tassi di base* diversi da cui dipende
tutto il resto.

Pretendiamo dal modello due cose ragionevoli, e supponiamo di ottenerle. La
prima è che individui la stessa quota di persone a cui l'esito è poi capitato:
diciamo il settanta per cento, cioè 35 persone su 50 in tutti e due i gruppi. La
seconda è che, quando dice sì, abbia ragione con la stessa frequenza nei due
gruppi, ancora il settanta per cento.

A questo punto non siamo più liberi di scegliere il numero dei falsi allarmi.
Perché 35 sì giusti siano il settanta per cento di tutti i sì, i sì devono
essere 50 in totale; e se i sì sono 50 e quelli giusti 35, i falsi allarmi
sono 15. Il risultato è lo stesso nei due gruppi, necessariamente, perché in
tutti e due l'esito riguarda cinquanta persone e abbiamo preteso gli stessi due
settanta per cento.

I falsi allarmi sono 15 in tutti e due i gruppi, ma provengono da insiemi di
persone di dimensione diversa. Nel Gruppo A le persone a cui l'esito non è
capitato sono 50, quindi i falsi allarmi sono 15 su 50: tre su dieci ricevono
un'accusa ingiusta. Nel Gruppo B, dove l'esito non è capitato a 150 persone,
i falsi allarmi sono 15 su 150: uno su dieci. Nel Gruppo A l'accusa
ingiusta arriva tre volte più spesso, senza che nessuno l'abbia voluto: il
fattore tre viene dal confronto fra 50 e 150, cioè dal numero di persone che,
in ciascun gruppo, possono ricevere un falso allarme.

Il teorema di Chouldechova afferma la stessa cosa in generale: quando i tassi
di base sono diversi, tre parità non possono valere insieme. Abbiamo appena
preteso le prime due. La prima è che il sì abbia lo stesso valore nei due
gruppi. La seconda è che il modello individui la stessa quota di persone a cui
l'esito è capitato, il che equivale a pretendere che gliene sfugga la stessa
quota: se delle cinquanta ne individua trentacinque, le altre quindici gli
sfuggono. La terza parità, quella venuta a mancare, è la stessa
quota di falsi allarmi; conta la quota e non il numero, perché nell'esempio il
numero coincide e la quota no.

Se ne garantisci due, la terza non può valere. È un vincolo dell'aritmetica,
che né un codice migliore né una maggiore quantità di dati possono eliminare.
Fanno eccezione soltanto due casi limite: un modello che non dà mai un
falso allarme, e un modello che non individua nessuna delle persone a cui
l'esito capita.

Il teorema non nomina la richiesta di dire sì alla stessa quota di persone in
ogni gruppo, ma neppure questa richiesta si salva. Se l'esito capita a una
persona su due in un gruppo e a una su quattro nell'altro, l'unico modo di
ottenere insieme la stessa quota di sì e gli stessi due tassi di errore è che
il modello dica i suoi sì a caso, cioè che non serva a niente.

Questo è il nocciolo della disputa su COMPAS. L'inchiesta di ProPublica
guardava i falsi allarmi e li trovava molto più frequenti fra gli imputati
neri, come i 15 falsi allarmi su 50 del Gruppo A. L'azienda guardava invece
quanto spesso il suo «alto rischio» si rivelava giusto, e trovava quasi la
stessa frequenza nei due gruppi, come il settanta per cento di sì giusti
dell'esempio. Avevano ragione entrambe.

Della stessa famiglia fanno parte altri due teoremi. Quello di Kleinberg e
colleghi riguarda i punteggi invece dei sì, e si può vedere con gli stessi due
gruppi. Se il punteggio è onesto (calibrato), anche la somma dei punteggi ha
un significato: letti come probabilità («70» vale 0,7), i punteggi di un
gruppo, sommati, danno in media il numero di persone che avranno l'esito, cioè
50 nel Gruppo A e 50 nel Gruppo B.

Pretendiamo ora che chi avrà l'esito riceva in media lo stesso punteggio nei
due gruppi, diciamo 60. In ciascun gruppo le cinquanta persone che avranno
l'esito, a 0,6 ciascuna, ricevono in tutto 30 di quei 50. I 20 che restano
vanno a chi non avrà l'esito: nel Gruppo A sono 50 persone, e il loro punteggio
medio è 40; nel Gruppo B sono 150, e il loro punteggio medio scende a circa 13.
La terza pretesa, un punteggio medio uguale nei due gruppi anche per chi non
avrà l'esito, non può essere soddisfatta, a meno che i due gruppi abbiano la
stessa frequenza dell'esito o che il modello non sbagli mai.

L'ultimo teorema, di Pleiss e colleghi, dice che cosa si può salvare. Un
punteggio che resta onesto può rendere uguale nei due gruppi una sola di
quelle due medie: quella di chi avrà l'esito, legata alle persone che
sfuggono, oppure quella di chi non l'avrà, legata ai falsi allarmi. Sono i due
errori di prima, contati sul punteggio invece che sui sì e sui no. Anche
questo ha un costo. Nel gruppo in cui il
modello sbaglia meno, a una parte delle persone, scelta a sorte, si assegna il
punteggio medio del gruppo invece del proprio: si rinuncia così a una parte di
ciò che il modello sa.

Se invece gli errori si contano sui sì e sui no, e non sul punteggio, il muro
si sposta. Confrontando lo stesso punteggio onesto con una soglia diversa nei
due gruppi, a volte si riesce a rendere uguali sia i falsi allarmi sia le
persone sfuggite, e il punteggio resta onesto. A non essere più uguale, allora,
è la frequenza con cui il sì si rivela giusto, come impone il teorema di
Chouldechova.

`````

`````{tab} Superiore

**Primo teorema** (Chouldechova, 2017), parità del valore predittivo. Il
risultato si fonda su un'identità algebrica esatta, che lega fra loro quattro
grandezze all'interno di un gruppo: la prevalenza $p = P(Y=1)$, il valore
predittivo positivo $\text{VPP}$ (la *precision* del capitolo di Machine
Learning), il tasso di falsi negativi $\text{FNR}=1-\text{TPR}$ e il tasso di
falsi positivi {cite}`chouldechova2017fair`:

$$
\text{FPR} \;=\; \frac{p}{1-p}\cdot\frac{1-\text{VPP}}{\text{VPP}}\cdot\bigl(1-\text{FNR}\bigr).
$$

Qui $p$ è la frazione reale di positivi nel gruppo,
$\text{VPP}=P(Y=1\mid\hat{Y}=1)$ è la probabilità che un positivo predetto sia
davvero positivo, e $\text{FNR}$ e $\text{FPR}$ sono i due tassi di errore.
L'identità si ricava dalle quattro caselle della matrice di confusione. Se il
gruppo conta $N$ persone, i veri positivi sono $\text{VP} = (1-\text{FNR})\,pN$
e i falsi positivi sono $\text{FP} = \text{FPR}\,(1-p)\,N$; dalla definizione
$\text{VPP} = \text{VP}/(\text{VP}+\text{FP})$ segue
$\text{FP}/\text{VP} = (1-\text{VPP})/\text{VPP}$, cioè

$$
\frac{\text{FPR}\,(1-p)}{(1-\text{FNR})\,p} \;=\; \frac{1-\text{VPP}}{\text{VPP}},
$$

e risolvendo rispetto a $\text{FPR}$ si ottiene l'identità, valida per ogni
classificatore che individui almeno un positivo, con $0 < p < 1$. La
conseguenza è drastica: se $\text{VPP}$ e $\text{FNR}$ sono fissati uguali
nei due gruppi e le prevalenze differiscono, $p_a \neq p_b$, allora i
$\text{FPR}$ sono necessariamente diversi. Fanno eccezione i casi
degeneri: $\text{VPP}=1$, cioè nessun falso positivo in nessuno dei due
gruppi, dove il prodotto si annulla; oppure $\text{FNR}=1$, cioè nessun
positivo individuato, dove $\text{VPP}$ vale zero o non è definito e
l'identità cessa di valere.

**Esempio.** Consideriamo due gruppi con prevalenze $p_a=0{,}50$ e
$p_b=0{,}25$, e un modello con lo *stesso* valore predittivo
$\text{VPP}=0{,}70$ e la *stessa* quota di positivi mancati
$\text{FNR}=0{,}30$ nei due gruppi. Ne segue anche $\text{TPR}=0{,}70$: è
rispettata perfino l'equal opportunity. Applicando l'identità si ottiene

$$
\text{FPR}_a = \frac{0{,}50}{0{,}50}\cdot\frac{0{,}30}{0{,}70}\cdot 0{,}70 = 0{,}30,
\qquad
\text{FPR}_b = \frac{0{,}25}{0{,}75}\cdot\frac{0{,}30}{0{,}70}\cdot 0{,}70 = 0{,}10.
$$

Il valore predittivo e il tasso di veri positivi sono gli stessi, eppure il
tasso di falsi positivi è tre volte più alto nel gruppo con prevalenza
maggiore: $0{,}30$ contro $0{,}10$. È la struttura del caso COMPAS
{cite}`angwin2016machine`. Nell'enunciato, tuttavia, non compare la
calibrazione: il teorema di Chouldechova riguarda il $\text{VPP}$, che è una
proprietà della decisione $\hat{Y}$ e non del punteggio $S$.

**Secondo teorema** (Kleinberg, Mullainathan e Raghavan, 2017), calibrazione.
Il risultato gemello, ottenuto in modo indipendente e quasi nello stesso
momento (i due preprint escono a un mese di distanza, nel settembre e
nell'ottobre del 2016), riguarda i punteggi continui
{cite}`kleinberg2017inherent`. Le tre condizioni in gioco sono la calibrazione
e i due **bilanciamenti di classe**: il punteggio *medio* ricevuto dai
positivi deve essere lo stesso nei due gruppi, e lo stesso deve valere per i
negativi. Le tre condizioni coesistono solo nei casi degeneri (prevalenze
identiche o predizione perfetta).

L'enunciato riguarda i punteggi medi e non i tassi della matrice di
confusione: il bilanciamento della classe positiva non coincide con
l'uguaglianza dei TPR delle decisioni sì o no. Ciò che chiede è che sia
uguale fra i gruppi la media $\mathbb{E}[S \mid Y=1, A=a]$, cioè $1$ meno il
tasso di falsi negativi *generalizzato*
$c_{\text{fn}} = \mathbb{E}[1-S \mid Y=1, A=a]$. Il bilanciamento della classe
negativa chiede l'uguaglianza del tasso di falsi positivi generalizzato
$c_{\text{fp}} = \mathbb{E}[S \mid Y=0, A=a]$. Se il punteggio vale solo
$0$ o $1$, i due tassi generalizzati si riducono a quelli della matrice di
confusione.

**Terzo risultato** (Pleiss e colleghi, 2017), calibrazione più un solo
vincolo d'errore. Con i tassi generalizzati il teorema precedente si può
riformulare così: calibrazione ed equalized odds *generalizzato* non possono
valere insieme, salvo prevalenze uguali o predittore perfetto. Pleiss e
colleghi {cite}`pleiss2017fairness`, fra i quali figurano Kleinberg e
Raghavan, riconoscono il risultato come dovuto a Kleinberg e lo estendono: con
prevalenze diverse, due vincoli di costo distinti qualsiasi, imposti insieme
alla calibrazione, costringono al predittore perfetto.

La parte nuova del lavoro è l'altra metà, quella costruttiva. Un vincolo alla
volta, sui falsi negativi oppure sui falsi positivi generalizzati, si può
soddisfare conservando la calibrazione, purché il costo d'errore del gruppo che
sbaglia di più non superi quello del predittore banale dell'altro gruppo. Si
parte da due classificatori calibrati, $h_a$ e $h_b$, uno per gruppo. Siano
$g_a$ e $g_b$ i costi d'errore generalizzati sui due gruppi (i falsi negativi
oppure i falsi positivi, secondo il vincolo scelto), e sia $b$ il gruppo che
sbaglia meno, $g_a(h_a) \ge g_b(h_b)$. Il nuovo classificatore del gruppo $b$
restituisce con probabilità $\alpha$ la prevalenza $p_b$ del gruppo (il
predittore banale $h^{p_b}$, che è calibrato ma non fornisce informazione) e
altrimenti $h_b(\mathbf{x})$. Poiché il costo della mistura è lineare in
$\alpha$, i costi dei due gruppi coincidono per

$$
\alpha \;=\; \frac{g_a(h_a) - g_b(h_b)}{g_b(h^{p_b}) - g_b(h_b)}.
$$

Gli autori dimostrano anche che, dati i migliori classificatori calibrati
disponibili per i due gruppi, nessun algoritmo che rispetti quel vincolo fa
meglio di questa randomizzazione di una quota delle predizioni. A perdere
accuratezza è il gruppo avvantaggiato.

L'ipotesi del teorema non è che il classificatore sia uno solo: nel loro
impianto ce n'è già uno per gruppo, e il rimedio che propongono ne costruisce
un terzo. L'ipotesi è che i classificatori di cui si rendono uguali gli errori
siano calibrati, ciascuno nel proprio gruppo, e che quegli errori siano
*generalizzati*, cioè medie dei punteggi restituiti e non conteggi di decisioni
binarie.

Il peso di queste ipotesi si vede aggirandole, perché allora
l'incompatibilità scompare. Consideriamo due gruppi con un punteggio calibrato
per costruzione in entrambi (l'etichetta è estratta con probabilità pari al
punteggio, quindi $P(Y=1\mid S=s, A=a)=s$ esattamente) e con punteggi
distribuiti come due Beta, $\text{Beta}(3;\,3)$ e
$\text{Beta}(2{,}7;\,3{,}3)$, le cui medie (che qui coincidono con le
prevalenze) valgono $0{,}50$ e $0{,}45$. Con una soglia per gruppo,
$0{,}584$ e $0{,}537$, si ottengono $\text{TPR}=0{,}489$ e
$\text{FPR}=0{,}202$ in tutti e due i gruppi, cioè l'equalized odds pieno; la
calibrazione resta intatta, perché le soglie non modificano $S$. A divergere è
il valore predittivo, $0{,}708$ contro $0{,}664$, come impone l'identità di
Chouldechova.

L'esempio non smentisce Pleiss. Qui è calibrato il punteggio $S$, mentre il
classificatore di cui abbiamo reso uguali gli errori è il sì o no che si
ottiene confrontandolo con la soglia. *Quello* non è calibrato: quando
dice sì ha ragione nel $70{,}8\%$ dei casi in un gruppo e nel $66{,}4\%$
nell'altro, mentre un sì o no calibrato dovrebbe avere sempre ragione, cioè
essere perfetto. L'ipotesi non è caduta: è stata aggirata cambiando
oggetto, e la conseguenza compare subito nel valore predittivo. Il
post-processing di Hardt, Price e Srebro sfrutta questa possibilità.

I numeri dell'esempio si possono ricalcolare in forma chiusa, senza bisogno di
una simulazione. Per $S \sim \text{Beta}(u,v)$ la massa di punteggio sopra la
soglia vale

$$
\mathbb{E}\bigl[S\,\mathbb{1}\{S \ge t\}\bigr]
   = \frac{u}{u+v}\,P\bigl(\text{Beta}(u+1,v) \ge t\bigr),
$$

dove $t$ è la soglia e $\mathbb{1}\{\cdot\}$ vale $1$ quando la condizione è
vera e $0$ altrimenti. A partire da questa massa, il TPR si ottiene dividendola
per la prevalenza $p$; il FPR sottraendo la massa da $P(S \ge t)$ e dividendo
il risultato per $1-p$; il VPP dividendo la massa per $P(S \ge t)$.

Per la terna dei criteri statistici, *independence*, *separation* e
*sufficiency*, il risultato è più severo, come riassumono Barocas, Hardt e
Narayanan {cite}`barocas2023fairness`: fuori dai casi degeneri, i tre criteri
sono incompatibili già a due a due. Independence e separation coesistono solo
se $A \perp Y$ oppure $\hat{Y} \perp Y$; independence e sufficiency solo se
$A \perp Y$; separation e sufficiency solo se $A \perp Y$ o la predizione è
perfetta. In questi enunciati, però, le tre condizioni riguardano lo stesso
predittore, e per questo il controesempio con le due Beta non li contraddice:
lì la calibrazione riguarda $S$ e l'equalized odds riguarda un $\hat{Y}$
ottenuto con due soglie.

`````

### Quel che i teoremi non dicono: i tassi di base sono misure

I tre risultati partono dallo stesso presupposto: il conflitto nasce quando i
tassi di base differiscono e la previsione non è perfetta. Il tasso di base,
però, non è un dato di natura: è la frequenza di un esito così come è stato
misurato, e quindi una grandezza che il bias di misura, quello delle etichette
distorte, può alterare. In COMPAS il tasso di base non è la frequenza dei
reati, ma quella dei riarresti. Se gli arresti dipendono anche da dove passano
le pattuglie, la difesa «il nostro punteggio è ugualmente affidabile rispetto a
quel tasso di base» si riferisce a un numero che contiene già il problema che
si voleva misurare.

Nessuno dei tre teoremi diventa per questo falso, perché sono catene di
uguaglianze che restano vere qualunque sia l'esito che si è deciso di
misurare. Cambia però ciò che se ne può concludere. Il teorema afferma che,
dati quei numeri, non si possono avere tutte le garanzie insieme; [non dice
che quei numeri siano quelli giusti, e non dice quale garanzia
conservare]{.pt-matita}. Limitarsi a concludere «tanto è una scelta di valori»
è vero, ma insufficiente, perché lascia credere che almeno le premesse del
conflitto siano solide, e una di esse non lo è.

`````{tab} Elementare

C'è una domanda che viene spontanea e che di solito non si trova scritta da
nessuna parte: *se i due gruppi hanno tassi di base diversi perché il mondo è
ingiusto, che cosa dimostra il teorema?*

Il teorema dimostra ciò che afferma, e niente di più: con quei numeri non puoi
avere tutte le garanzie insieme. Non dice però che quei numeri descrivano
fedelmente la realtà. Prendi due quartieri in cui avvengono esattamente gli
stessi reati, dieci in ciascuno. Nel primo passano molte pattuglie, e dei
dieci reati ne vengono registrati nove; nel secondo ne passano poche, e ne
vengono registrati cinque. I reati sono gli stessi, ma i due «tassi di base»
no: nove contro cinque. Il teorema continua a valere, e continua a
costringerti a scegliere; ma il divario che lo fa scattare l'ha prodotto lo
strumento di misura, non il mondo.

In pratica le domande da porsi sono due. La prima è «quale garanzia
di equità pretendo?», ed è quella che il teorema pone. La seconda viene prima,
e quasi sempre si dimentica: «l'esito che sto prevedendo è davvero quello che
mi interessa, o è solo quello che qualcuno ha registrato?». Chi si ferma
alla prima domanda impara a scegliere bene dentro un problema posto male.

`````

`````{tab} Superiore

L'osservazione compare anche nei lavori della stessa Chouldechova. Fogliato,
G'Sell e Chouldechova {cite}`fogliato2020fairness` studiano come valutare
l'equità quando l'etichetta osservata è una versione rumorosa e
sistematicamente distorta di quella d'interesse, come accade quando l'arresto
viene usato come proxy del reato. Concludono che anche piccole distorsioni
nell'etichetta osservata possono mettere in discussione le conclusioni di
un'analisi condotta su di essa.

Il meccanismo si vede con una costruzione minima. Consideriamo due gruppi con
lo stesso tasso di base vero, che differiscono solo per la probabilità che
il fatto venga rilevato: $0{,}90$ nel primo, $0{,}50$ nel secondo. In
entrambi i gruppi il punteggio è calibrato per costruzione rispetto
all'etichetta osservata. Le prevalenze vere coincidono, quelle *osservate* no;
il teorema, che si applica all'etichetta «arresto», dichiara allora
inevitabile un divario interamente prodotto dalla misura.

Ne segue una regola di lettura: ogni volta che si scrive $P(Y=1)$, occorre
ricordare che $Y$ è un dato raccolto da qualcuno, in un luogo, secondo un
criterio. La formalizzazione resta legittima a patto di non scambiare $Y$, che
è la registrazione del fenomeno, per il fenomeno stesso.

`````

## Attenuare il bias: tre punti di intervento

Anche se una soluzione definitiva non esiste, il divario si può comunque
ridurre, con interventi che si distinguono per il *momento* in cui agiscono.
Prima dell'addestramento si può intervenire sui dati; durante l'addestramento,
sulla funzione obiettivo, a cui si aggiunge un termine che penalizza le
disparità; dopo, sulle decisioni già prodotte.

`````{tab} Elementare

In una gara di corsa un gruppo di atleti parte più indietro degli altri. Per
rimediare puoi intervenire in tre momenti diversi.

Prima della gara puoi sistemare la linea di partenza correggendo i dati:
dai più peso a certi esempi e meno ad altri (uno conta come due, un altro come
mezzo), oppure ne raccogli di nuovi. I pesi si scelgono in modo che, contando
con i pesi, la quota di chi ce l'ha fatta sia la stessa in ogni gruppo. A quel
punto sapere a quale gruppo appartiene una persona non dice più niente
sull'esito che ha avuto, e la linea sistemata vale per tutte le gare
successive.

Durante la gara puoi cambiare le regole. Al modello si chiede di sbagliare il
meno possibile, e in più gli si assegna una penalità ogni volta che sbaglia
più su un gruppo che sull'altro, come un giudice che toglie punti a chi taglia
la strada. Sei tu a decidere quanti punti togliere, e da questa scelta dipende
quanta accuratezza si sacrifica per l'equità.

Dopo la gara puoi spostare il traguardo. Il modello resta com'è, ma la soglia
di punteggio oltre la quale si dice sì viene fissata più in alto per un gruppo
e più in basso per l'altro, finché i due tassi di errore non coincidono (quando
due soglie non bastano, una parte dei casi si decide a sorte).

[Nessuno dei tre interventi è privo di costi]{.pt-matita}. Riequilibrare i dati
può abbassare l'accuratezza per tutti. Spostare il traguardo rende uguali gli
errori senza modificare il punteggio, che resta onesto come prima; a rimetterci
è il «sì», che dopo l'intervento vale di più in un gruppo che nell'altro.
Questo intervento è delicato per una ragione evidente: comporta trattare due
persone in modo diverso a seconda del gruppo, il che è proprio il difetto da
cui eravamo partiti. C'è chi lo considera l'unico rimedio serio e chi lo
considera a sua volta una discriminazione, e la discussione è aperta anche fra
i giuristi.

`````

`````{tab} Superiore

- **Pre-processing.** Si trasforma il dataset prima dell'addestramento. Nel
  *reweighing* di Kamiran e Calders {cite}`kamiran2012preprocessing` ogni
  esempio con gruppo $a$ ed esito $y$ riceve il peso
  $w(a,y) = P(A=a)\,P(Y=y)\,/\,P(A=a,\,Y=y)$, con le probabilità stimate come
  frequenze sul campione. Con questi pesi la distribuzione congiunta si
  fattorizza, cioè $Y$ diventa indipendente da $A$, e l'effetto sperato a
  valle è un classificatore più vicino alla parità demografica. In
  alternativa si ricampionano i gruppi sottorappresentati, oppure si apprende
  una rappresentazione da cui l'attributo protetto non si possa ricostruire.
  Il vantaggio è che questi metodi non dipendono dal modello usato a valle. Il
  limite è che togliere le feature che fanno da *proxy* dell'attributo
  raramente basta, perché il gruppo si ricava dalla loro combinazione.
- **In-processing.** Si modifica l'obiettivo di addestramento aggiungendo un
  vincolo o un termine di regolarizzazione di equità: per esempio si minimizza
  $\mathcal{L}_{\text{pred}} + \lambda\,\mathcal{L}_{\text{fair}}$, dove
  $\mathcal{L}_{\text{fair}}$ penalizza il divario di TPR/FPR fra i gruppi e
  $\lambda$ regola il compromesso equità-accuratezza. Poiché i tassi contano
  decisioni binarie e non sono derivabili, in pratica si penalizza un
  surrogato continuo, per esempio il divario fra i punteggi medi dei gruppi
  calcolati sui soli positivi. Appartengono a questa famiglia
  l’*adversarial debiasing*, in cui un avversario cerca di ricavare $A$
  dall'uscita del modello (e, per l'equalized odds, anche dall'esito vero) e
  il modello impara a impedirglielo {cite}`zhang2018mitigating`, e le
  riduzioni di Agarwal e colleghi, che risolvono il problema vincolato come
  una sequenza di classificazioni pesate {cite}`agarwal2018reductions`.
- **Post-processing.** Si lascia intatto il modello e si modificano le
  soglie. Hardt, Price e Srebro {cite}`hardt2016equality` mostrano come
  ricavare, a partire da un qualsiasi punteggio già addestrato, soglie per
  gruppo (eventualmente randomizzate) che raggiungono l'equalized odds, con
  una costruzione geometrica sulle curve ROC dei due gruppi.

I risultati di impossibilità restano validi anche qui, e il post-processing è
il caso in cui si vede meglio che cosa garantiscono queste tecniche. Le soglie
per gruppo raggiungono l'equalized odds senza modificare il punteggio, e
quindi senza alterarne la calibrazione; non possono però mantenere uguale
anche il valore predittivo, che diverge fra i gruppi non appena le prevalenze
differiscono. [Nessuno dei tre interventi elimina il conflitto]{.pt-matita}:
ciascuno si limita a trasformarlo nella scelta di *quale* criterio
privilegiare, e quella scelta non è tecnica.

`````

## Equità individuale

Le definizioni di gruppo considerano ciò che accade in media all'interno di
ciascun gruppo. Una famiglia alternativa sposta l'attenzione sul singolo
individuo: due persone che si somigliano devono ricevere lo stesso
trattamento, qualunque sia il gruppo a cui appartengono. È la strada aperta da
Cynthia Dwork e colleghi {cite}`dwork2012fairness`, con un titolo che enuncia
già una tesi: *fairness through awareness*, «equità attraverso la
consapevolezza».

Il titolo si contrappone alla *fairness through unawareness*, l'idea
diffusa che per non discriminare basti togliere dagli input l'attributo
protetto. Il gruppo, però, si ricostruisce lo stesso, perché altre
caratteristiche fanno da *proxy* e la loro combinazione lo rivela: nel caso
Amazon il genere si leggeva già nel nome di un college per sole donne.

`````{tab} Elementare

L'idea è intuitiva: due persone simili devono ricevere esiti simili. Se due
candidati hanno percorso, competenze ed esperienza quasi identici, il modello
non può approvarne uno e respingere l'altro solo perché appartengono a
gruppi diversi. La pretesa, inoltre, cresce con la somiglianza: due
candidati molto diversi possono ricevere esiti molto diversi, e due candidati
che si distinguono per pochissimo devono ricevere esiti quasi uguali. Il
modello non può allontanarli più di quanto li allontani il metro con cui li
misuriamo.
Si tratta di un principio di coerenza fra individui, non di una condizione
sulle medie: non chiede di trattare bene i gruppi, ma di non fare distinzioni
ingiustificate fra persone vicine.

La difficoltà sta tutta nella parola *simili*: simili rispetto a che cosa? Due
curriculum possono essere vicini per titoli di studio e lontani per
esperienza, e resta da stabilire chi decide quale metro usare. [Definire la
somiglianza «giusta» è difficile quanto il problema di equità da cui si era
partiti]{.pt-matita}, e spesso il metro scelto contiene le stesse distorsioni
che si volevano eliminare.

`````

`````{tab} Superiore

Formalmente, siano $d(\mathbf{x}_i, \mathbf{x}_j)$ una metrica di distanza fra
individui e $D$ una distanza fra distribuzioni di esito. Il classificatore,
che a ogni individuo associa una distribuzione sugli esiti, deve essere
Lipschitz {cite}`dwork2012fairness`:

$$
D\bigl(M(\mathbf{x}_i),\, M(\mathbf{x}_j)\bigr) \;\le\; d(\mathbf{x}_i, \mathbf{x}_j),
$$

dove $M(\mathbf{x})$ è la distribuzione di esito assegnata a $\mathbf{x}$ e
$D$ è, per esempio, la distanza di variazione totale fra distribuzioni. In
altri termini, individui vicini secondo $d$ ricevono esiti vicini secondo $D$,
e il modello non può separare a piacere due punti che la metrica dichiara
simili. È una garanzia sul singolo, più fine dell'equità di gruppo, ma le due
nozioni sono collegate. Un $M$ Lipschitz rispetta la parità demografica fra
due gruppi a meno di un termine (lemma 3.1 del lavoro) che, con la variazione
totale, è limitato dalla distanza di trasporto, detta *Earthmover*, fra le
distribuzioni dei due gruppi misurata con $d$ (teorema 3.3). Gruppi vicini
secondo $d$ ricevono quote simili senza che lo si imponga;
gruppi lontani possono riceverne di molto diverse.

Tuttavia [l'equità individuale sposta l'intera difficoltà su
$d$]{.pt-matita}: la metrica di somiglianza specifica del compito è assunta
come *data*, mentre in pratica sceglierla è proprio il giudizio di valore che
si voleva rendere oggettivo. Per questo l'equità individuale, elegante sul
piano teorico, è raramente applicabile così com'è.

`````

## Il conflitto, coi numeri

Il conflitto si può osservare con un esperimento riproducibile. Inventiamo due
gruppi di persone e assegniamo a ciascuna un punteggio di rischio onesto per
costruzione: se il punteggio vale $0{,}7$, l'esito si verifica davvero sette
volte su dieci, allo stesso modo in entrambi i gruppi (è la calibrazione per
gruppo). L'unica differenza è che l'esito è complessivamente più frequente in
un gruppo che nell'altro: sono i tassi di base diversi da cui partono i
risultati di impossibilità. Applichiamo poi la stessa soglia a tutti, e
contiamo gli errori gruppo per gruppo.

`````{tab} Elementare

Il punteggio funziona come un dado truccato: se una persona ha punteggio
$0{,}7$, tiriamo un dado che dà sì sette volte su dieci, e il risultato del
lancio diventa il suo esito reale. Il dado segue la stessa regola per
tutti; fra i due gruppi cambia soltanto quante persone hanno un punteggio
alto.

`````

`````{tab} Superiore

L'etichetta reale è estratta con probabilità pari al punteggio,
$P(Y=1\mid S=s)=s$, in modo identico nei due gruppi: il punteggio è
calibrato per costruzione. Differisce solo la distribuzione marginale di
$S$ (due Beta di media $0{,}50$ e $0{,}33$), e con essa la prevalenza
$p=\mathbb{E}[S]$.

`````

Il programma genera a caso i due gruppi e stampa, riga per riga, gli errori
che il modello commette in ciascuno di essi.

```python
import numpy as np

rng = np.random.default_rng(0)

def genera_gruppo(n, alpha, beta):
    # Il punteggio è calibrato per costruzione: P(Y=1 | S=s) = s
    s = rng.beta(alpha, beta, size=n)          # punteggio in [0,1]
    y = (rng.random(n) < s).astype(int)        # etichetta vera: 1 con probabilità s
    return s, y

# I due numeri decidono quanti punteggi alti girano nel gruppo: piu' il primo
# supera il secondo, piu' il gruppo e' spostato verso i punteggi alti.
# Gruppo A: rischio di base più alto; Gruppo B: più basso
sA, yA = genera_gruppo(20000, 3.0, 3.0)        # media score ~0,50
sB, yB = genera_gruppo(20000, 2.0, 4.0)        # media score ~0,33

soglia = 0.5

def tassi(s, y, t):
    yhat = (s >= t).astype(int)
    sel = yhat.mean()                # selection rate: quota di sì
    tpr = yhat[y == 1].mean()        # veri positivi / positivi reali
    fpr = yhat[y == 0].mean()        # falsi positivi / negativi reali
    ppv = y[yhat == 1].mean()        # valore predittivo positivo (precision)
    return sel, tpr, fpr, ppv

for nome, s, y in [("A", sA, yA), ("B", sB, yB)]:
    sel, tpr, fpr, ppv = tassi(s, y, soglia)
    print(f"Gruppo {nome}: base={y.mean():.3f}  selection={sel:.3f}  "
          f"TPR={tpr:.3f}  FPR={fpr:.3f}  VPP={ppv:.3f}")

# Calibrazione per gruppo: in ogni fascia di punteggio, quante volte
# l'esito e' accaduto davvero. Se il punteggio non mente, i due numeri
# di una stessa fascia sono vicini, e vicini al punteggio medio.
bins = np.linspace(0, 1, 6)
print("\nCalibrazione (fascia di punteggio -> quante volte l'esito e' accaduto):")
for nome, s, y in [("A", sA, yA), ("B", sB, yB)]:
    idx = np.clip(np.digitize(s, bins) - 1, 0, len(bins) - 2)
    riga = [f"[{bins[b]:.1f},{bins[b+1]:.1f})->{y[idx == b].mean():.2f}"
            for b in range(len(bins) - 1)]
    print(f"  Gruppo {nome}:", "  ".join(riga))

# Seconda prova: una soglia diversa per ciascun gruppo. Le due soglie non
# hanno niente di magico: si fanno scorrere finche' i due tassi di errore
# non coincidono, ed e' cosi' che sono stati trovati 0,72 e 0,57.
# Il punteggio non viene toccato, quindi resta calibrato.
print("\nCon una soglia per gruppo (0,72 per A e 0,57 per B):")
for nome, s, y, t in [("A", sA, yA, 0.72), ("B", sB, yB, 0.57)]:
    sel, tpr, fpr, ppv = tassi(s, y, t)
    print(f"  Gruppo {nome}: TPR={tpr:.3f}  FPR={fpr:.3f}  VPP={ppv:.3f}")
```

```text
Gruppo A: base=0.500  selection=0.502  TPR=0.658  FPR=0.346  VPP=0.656
Gruppo B: base=0.329  selection=0.188  TPR=0.348  FPR=0.110  VPP=0.607

Calibrazione (fascia di punteggio -> quante volte l'esito e' accaduto):
  Gruppo A: [0.0,0.2)->0.16  [0.2,0.4)->0.31  [0.4,0.6)->0.50  [0.6,0.8)->0.69  [0.8,1.0)->0.85
  Gruppo B: [0.0,0.2)->0.13  [0.2,0.4)->0.29  [0.4,0.6)->0.48  [0.6,0.8)->0.67  [0.8,1.0)->0.81

Con una soglia per gruppo (0,72 per A e 0,57 per B):
  Gruppo A: TPR=0.215  FPR=0.056  VPP=0.795
  Gruppo B: TPR=0.219  FPR=0.055  VPP=0.660
```

Le prime colonne indicano, per ciascun gruppo, quanto è frequente l'esito
(`base`) e a quante persone il modello dice sì (`selection`). `TPR` e `VPP`
hanno lo stesso numeratore, i veri positivi, ma denominatori diversi:
$\text{TPR}=\text{VP}/(\text{VP}+\text{FN})$ misura quanti dei positivi reali
il modello individua, e $\text{VPP}=\text{VP}/(\text{VP}+\text{FP})$, il
*valore predittivo positivo*, misura quanto vale un suo sì. Su questa
differenza si fonda il teorema di Chouldechova. Fra le due colonne c'è il
`FPR`, la quota di falsi allarmi fra i negativi reali. Con ventimila persone
per gruppo, le differenze in gioco sono molto più grandi del rumore di
campionamento.

Le due righe della calibrazione si leggono così: `[0.0,0.2)->0.16` vuol dire
che, fra le persone con punteggio compreso fra zero e zero virgola due, l'esito
si è poi verificato nel $16\%$ dei casi. Le due righe sono molto simili: in
ogni fascia di punteggio le frazioni dei due gruppi distano al più quattro
centesimi. Quella frazione è vicina alla media dei punteggi *delle persone che
cadono in quella fascia*, non al centro della fascia. Nella prima fascia, che
va da zero a zero virgola due, le persone si concentrano verso l'estremo
superiore, e per questo si legge $0{,}16$ e non $0{,}10$. La calibrazione per
gruppo è rispettata.

Fra i due gruppi restano piccole differenze, tutte nello stesso verso, che non
indicano un difetto. All'interno di una stessa fascia il Gruppo B ha più
punteggi vicini all'estremo inferiore, e la media della fascia ne risente. A
produrle è soprattutto l'ampiezza delle fasce; nell'ultima, dove il Gruppo B ha
poco più di cento persone, pesa di più il caso. Il punteggio, in ogni modo, non
viene meno alla sua promessa.

Eppure, con la soglia unica, la quota di falsi allarmi è tre volte più alta
nel Gruppo A ($0{,}346$ contro $0{,}110$), e diverge nettamente anche il TPR
($0{,}658$ contro $0{,}348$). Vengono meno le due parità degli errori che
compongono l'equalized odds: quella dei falsi allarmi e quella dei casi
individuati.

Se ne conclude spesso che quei tassi *non si possano* allineare, ma la
conclusione è sbagliata. Le ultime righe stampate, quelle con una soglia
diversa per gruppo, li allineano ($0{,}215$ contro $0{,}219$ e $0{,}056$
contro $0{,}055$), senza modificare né il punteggio né le frequenze di base,
che restano $0{,}50$ e $0{,}33$. A cambiare è il valore predittivo, che con
la soglia unica differiva di poco ($0{,}656$ contro $0{,}607$) e ora vale
$0{,}795$ nel Gruppo A contro $0{,}660$ nel Gruppo B: quando il modello dice
sì, ha ragione molto più spesso in un gruppo che nell'altro.

[È esattamente ciò che afferma il teorema: delle tre garanzie se ne possono
ottenere al più due alla volta]{.pt-matita}. Un esperimento non dimostra
un'impossibilità, ma mostra la forma del vincolo e il fatto che la scelta è
reale. Si possono rendere uguali gli errori, accettando che il «sì» valga meno
in un gruppo, oppure rendere uguale l'affidabilità del sì, accettando tassi di
errore diversi.

`````{tab} Elementare

Si torna così all'inchiesta su COMPAS. Nella disputa reale le due parti
guardavano due colonne diverse della stessa tabella, e nessuna delle due
mentiva: i falsi allarmi erano molto diversi nei due gruppi, mentre il sì si
rivelava giusto quasi con la stessa frequenza: nel $63\%$ dei casi per gli
imputati neri e nel $59\%$ per i bianchi. La nostra simulazione a soglia unica
si comporta allo stesso modo: il `VPP` vale $0{,}656$ e $0{,}607$, valori
vicini ma non uguali.

Nelle righe con le due soglie una colonna è quasi uguale nei due gruppi e
l'altra no, come nella disputa reale, ma a parti invertite: a coincidere, o
quasi, sono gli errori, e la differenza si sposta tutta sul valore del «sì»,
$0{,}795$ contro $0{,}660$. Qui la disparità denunciata da ProPublica sparisce,
e a non reggere più è la difesa dell'azienda. Il caso limite della disputa
reale, con il sì che vale esattamente lo stesso e i falsi allarmi diversi, è
quello dei due gruppi di cento e duecento persone.

Resta però una differenza fra la simulazione e la realtà. Nella simulazione
abbiamo deciso noi la frequenza dell'esito nei due gruppi; con persone reali
qualcuno deve contarla, e la conta con gli strumenti che ha.

`````

`````{tab} Superiore

La configurazione a soglia unica riproduce il divario nei tassi di errore
misurato su COMPAS {cite}`angwin2016machine`, e anche la parità soltanto
approssimativa del VPP: $0{,}656$ contro $0{,}607$ qui, circa $0{,}63$ contro
$0{,}59$ nei dati dell'inchiesta. A essere calibrato per costruzione, nella
simulazione, è il punteggio. La configurazione a due soglie riproduce il
post-processing di Hardt, Price e Srebro {cite}`hardt2016equality`, e mostra
che cosa si perde a valle: i VPP dei due gruppi si separano, cioè viene meno
anche la parità approssimativa del valore predittivo, il criterio rivendicato
da Northpointe {cite}`dieterich2016compas`. Anche qui vale l'avvertenza sui
tassi di base come grandezze misurate: nella simulazione sono noti per
costruzione, mentre su dati reali si stimano da etichette che possono essere a
loro volta distorte.

`````

## Nessuna metrica è «quella giusta»

La domanda «questo modello è equo?» è mal posta finché non si specifica
*secondo quale criterio*. Parità demografica, equalized odds, calibrazione ed
equità individuale sono definizioni diverse e in tensione fra loro, e non
approssimazioni successive di un'unica verità nascosta: ciascuna è sensata in
certi contesti e inaccettabile in altri. In uno screening di massa per una
malattia grave conta soprattutto non mancare i malati, e allora si pretende
lo stesso tasso di veri positivi; nella concessione di un mutuo conta che un
punteggio abbia lo stesso significato per tutti, e allora si pretende la
calibrazione. Alla stessa domanda si danno due risposte diverse perché, nei
due casi, l'errore più grave è diverso.

La statistica fa fino in fondo ciò che può fare: elenca le opzioni,
quantifica il costo di ciascuna e indica quali si escludono a vicenda. A quel
punto si ferma, e [la scelta va fatta apertamente da qualcuno che se ne
assume la responsabilità]{.pt-matita}, invece di finire nascosta in una riga
di codice che nessuno legge.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- In questo contesto bias vuol dire *pregiudizio*: non va confuso con il
  numero dentro il neurone né con l'errore di un modello troppo semplice, che
  portano lo stesso nome.
- Il pregiudizio di solito non nasce nel codice: entra prima, da quattro porte.
  Il passato è ingiusto; di alcuni gruppi ci sono pochi esempi; ciò che è
  scritto nei dati non è la cosa che credevamo («arrestato» al posto di «ha
  commesso un reato»); infine il modello si morde la coda, perché le sue
  decisioni di oggi diventano i dati di domani.
- Le porte si vedono solo se qualcuno descrive come sono stati prodotti i
  dati. La scheda tecnica di un dataset dice per iscritto chi l'ha costruito e
  perché, chi c'è e chi manca, come sono state messe le etichette e per quali
  usi va bene. La scheda di un modello dice quanto sbaglia gruppo per gruppo,
  perché una media alta può nascondere un gruppo piccolo su cui il modello
  tira a indovinare.
- Per misurare il pregiudizio si usa la tabella a quattro caselle del capitolo
  di Machine Learning, compilata un gruppo alla volta, e si confrontano tre
  numeri: quanti dei casi veri il modello individua, quanti falsi allarmi dà e
  quanto spesso un suo sì è giusto.
- Esistono più idee di equità, tutte ragionevoli: la stessa quota di sì per
  tutti; gli stessi errori per tutti; lo stesso significato del punteggio, che
  non è un voto ma una previsione di probabilità; e un sì che abbia ragione con
  la stessa frequenza in ogni gruppo. Quando l'esito è più frequente in un
  gruppo che nell'altro, e il modello non è infallibile, non si possono avere
  tutte insieme, e il muro è preciso: fra l'affidabilità del sì, il tasso di
  falsi allarmi e la quota di persone che sfuggono se ne ottengono al più due
  alla volta, mai tre.
- L'esempio che lo mostra si calcola a mano, con due gruppi di cento e duecento
  persone. Se pretendi di individuare la stessa quota di persone a cui l'esito
  è poi capitato *e* di avere la stessa affidabilità quando dici sì, ottieni 15
  falsi allarmi in tutti e due i gruppi. Il numero è lo stesso, ma da una parte
  sono 15 innocenti su 50 e dall'altra 15 su 150: il *tasso* di falsi allarmi è
  tre volte più alto, e non l'hai scelto tu.
- La frequenza dell'esito è un numero misurato da qualcuno, non un dato di
  natura: se è la frequenza degli arresti invece che dei reati, il calcolo che
  ti costringe a scegliere poggia su una misura distorta.
- Il problema si può attenuare ma non risolvere, e si può intervenire in tre
  momenti: prima della gara (sistemando i dati), durante (cambiando le regole
  dell'addestramento) o dopo (usando una soglia diversa per gruppo).
- Quale garanzia pretendere è una decisione, non il risultato di un calcolo,
  e va presa alla luce del sole.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il bias di solito non nasce nel codice ma a monte, nei dati: un passato
  iniquo, un campione non rappresentativo, etichette-proxy distorte e un
  *feedback loop* che si autoconferma. *Bias in, bias out*
  {cite}`mehrabi2021survey`.
- I datasheet {cite}`gebru2021datasheets` e le model card
  {cite}`mitchell2019model` documentano dataset e modelli per fasi
  (motivazione, composizione, raccolta, etichettatura, usi, distribuzione,
  manutenzione) e con analisi disaggregate per gruppo; non correggono il bias,
  ma lo rendono ispezionabile. Per i sistemi ad alto rischio l'AI Act chiede di
  documentare, ove pertinente, l'origine e la preparazione dei dati.
- L'equità di gruppo si misura con la matrice di confusione del capitolo di
  Machine Learning, calcolata *separatamente per gruppo*. I criteri sono
  quattro: parità demografica (stessa quota di sì), equalized odds (stessi TPR
  e FPR) {cite}`hardt2016equality`, parità del valore predittivo (un sì ha
  ragione con la stessa frequenza in ogni gruppo) e calibrazione (il punteggio
  è la probabilità dell'esito in ogni gruppo, proprietà di $S$ e non di
  $\hat{Y}$).
- I risultati di impossibilità sono tre, distinti e da non confondere.
  Chouldechova {cite}`chouldechova2017fair`: fra la parità del valore
  predittivo e quelle dei due tassi d'errore, al più due su tre. Kleinberg,
  Mullainathan e Raghavan {cite}`kleinberg2017inherent`: la calibrazione e i
  due bilanciamenti di classe (punteggi medi, non tassi) non coesistono. Pleiss
  e colleghi {cite}`pleiss2017fairness`: la calibrazione è compatibile con un
  solo vincolo d'errore alla volta, sotto l'ipotesi che i classificatori di cui
  si rendono uguali gli errori siano calibrati, ciascuno nel proprio gruppo. Il
  primo dei tre è il nodo del caso COMPAS {cite}`angwin2016machine`, in cui
  ProPublica e Northpointe {cite}`dieterich2016compas` avevano ragione
  entrambe.
- I tassi di base da cui nasce il conflitto sono grandezze *misurate*: su
  COMPAS sono riarresti, non reati, e il bias di misura li altera
  {cite}`fogliato2020fairness`. Il teorema resta vero, ma non è garantito che
  le sue premesse siano neutrali.
- Il bias si può attenuare ma non eliminare, intervenendo in pre-processing
  (riequilibrio dei dati), in-processing (vincoli/regolarizzazione di equità)
  o post-processing (soglie per gruppo, che raggiungono l'equalized odds
  lasciando intatta la calibrazione, a scapito della parità del VPP).
- L’equità individuale {cite}`dwork2012fairness` chiede esiti simili per
  individui simili, ma sposta la difficoltà sulla definizione di «simile».
- Nessuna metrica è «quella giusta»: scegliere il criterio di equità è una
  decisione di valore, non un calcolo.
```

`````

L'equità riguarda ciò che il modello fa alle persone su cui decide. La
{doc}`sezione su privacy e robustezza </AIResponsabile/privacy-e-robustezza>`
pone una domanda diversa: che cosa il modello conserva delle persone su cui è
stato addestrato, e che cosa ne lascia trapelare; e che cosa un avversario può
fargli fare con un input costruito apposta.
