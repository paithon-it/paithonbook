---
titolo_ricerca: "AI responsabile: la tecnologia non è neutra"
descrizione: "Che cos'è l'AI responsabile: il caso COMPAS, le tre famiglie di
  danno, perché il tema esplode adesso e perché non è solo un problema tecnico."
---
# AI responsabile: la tecnologia non è neutra

```{image} ../figures/aperture/ai-responsabile.png
:class: pt-apertura only-light
:width: 100%
:alt: Una bilancia della giustizia con sopra un quadrante a lancetta.
```

```{image} ../figures/aperture/ai-responsabile-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una bilancia della giustizia con sopra un quadrante a lancetta.
```

**COMPAS** è un software venduto ai tribunali statunitensi che assegna a ogni
imputato un punteggio di rischio da 1 a 10: un algoritmo stima quanto è
probabile, rispetto a un gruppo di riferimento, che quella persona torni a
delinquere. I giudici consultano questi punteggi quando decidono se un imputato
aspetterà il processo a casa o in carcere, se concedergli la libertà vigilata e
quanti anni di pena infliggergli. Nel maggio del 2016 la redazione
investigativa di ProPublica dedica al software un'inchiesta destinata a
diventare un caso di scuola {cite}`angwin2016machine`. Julia Angwin e i suoi
colleghi ricostruiscono i punteggi di oltre settemila imputati della contea di
Broward, in Florida, e li confrontano con ciò che è accaduto davvero nei due
anni successivi. Il risultato è netto: fra gli imputati che in quei due anni
*non* erano stati riarrestati, quelli neri erano stati etichettati «ad alto
rischio» quasi il doppio delle volte rispetto ai bianchi. La macchina, pensata
per essere più imparziale di un giudice in carne e ossa, aveva ereditato un
pregiudizio.

Nessuno aveva scritto quel pregiudizio nel codice, perché il pregiudizio stava
nei dati. Un sistema di questo tipo non impara chi ha commesso un reato, dato
che nessun archivio registra questa informazione: impara chi è stato
arrestato, che è un'altra cosa. Se in un quartiere passano più pattuglie, ad
esempio, lì si registrano più reati anche quando non ne avvengono di più, e chi
vi abita entra negli archivi con più precedenti. Il modello ricava da quel
registro una regolarità che è vera nei dati e ingiusta verso le persone. Se lo
strumento di misura è distorto, anche i numeri che produce lo sono, per quanto
siano corretti i calcoli eseguiti su di essi.

Un anno prima, in un laboratorio del MIT, la ricercatrice Joy Buolamwini si era
imbattuta in un problema che la toccava personalmente: i sistemi commerciali di
analisi del volto non rilevavano il suo viso, cioè non si accorgevano che
nell'immagine ce ne fosse uno, a meno che non indossasse una maschera bianca.
Nel 2018, insieme a Timnit Gebru, misura il fenomeno in modo sistematico su tre
prodotti in commercio, nello studio *Gender Shades*
{cite}`buolamwini2018gender`. Nel classificare il genere, gli stessi sistemi
sbagliano in meno di un caso su cento con gli uomini dalla pelle chiara; con le
donne dalla pelle scura l'errore va, a seconda del prodotto, da un caso su
cinque a più di uno su tre. L'errore, quindi, non è distribuito a caso fra le
persone, ma colpisce sempre gli stessi gruppi.

I due episodi portano alla stessa conclusione: un modello non è uno strumento
neutro, perché impara dai dati, e i dati contengono la storia, le
disuguaglianze e i punti ciechi di chi li ha prodotti e raccolti. [Un
algoritmo può quindi essere impeccabile nel codice e ingiusto nei suoi
effetti]{.pt-matita}.

`````{tab} Elementare

Una bilancia tarata soltanto su uomini adulti non ha niente di rotto. Se però
ci sale sopra un bambino, segna un peso sbagliato, perché è stata tarata in un
mondo senza bambini. Un modello di intelligenza artificiale si comporta allo
stesso modo: impara dagli esempi, e se gli esempi ritraggono soprattutto un
certo tipo di persone, funziona bene con quelle e peggio con tutte le altre. Un
sistema di riconoscimento facciale addestrato per lo più su volti chiari
sbaglia di più sui volti scuri, perché di volti scuri ne ha visti pochissimi.

La bilancia mostra il primo dei due modi in cui il pregiudizio entra in un
modello. Nel caso del tribunale è in gioco il secondo, e confondere i due modi
porta a conclusioni sbagliate. Lì i dati sugli imputati neri non mancavano
affatto, anzi erano numerosi; il problema è che dicevano una cosa diversa da
quella che sembravano dire. Nel registro non c'è scritto «ha commesso un
reato», ma «è stato arrestato», e chi viene arrestato dipende anche da dove
passano le pattuglie. È come stabilire quali quartieri sono più rumorosi
contando le segnalazioni arrivate al comune: in questo modo misuri anche, e
forse soprattutto, quali abitanti hanno l'abitudine di segnalare. Non serve un
programmatore in malafede: il registro è come uno specchio deformante, e il
modello riproduce il mondo così come lo vede in quello specchio, difetti
compresi.

L'azienda che vendeva il software rispose con una misura propria, anch'essa
corretta: fra gli imputati che il sistema aveva etichettato «ad alto rischio»,
la proporzione dei riarrestati era quasi la stessa, che fossero neri o bianchi.
Nessuna delle due misure è truccata, eppure portano a conclusioni contrarie.
E ProPublica non guardava soltanto i falsi allarmi, ma anche l'errore
opposto: le persone poi riarrestate che il sistema aveva messo fra quelle «a
basso rischio». Questo secondo errore capitava più spesso con i bianchi.

Le richieste in gioco sono quindi tre. L'azienda voleva che l’«alto rischio»
si rivelasse giusto con la stessa frequenza nei due gruppi. ProPublica voleva
che fossero ugualmente frequenti nei due gruppi anche i due errori: l'allarme
dato a chi poi non viene riarrestato, e l'allarme mancato per chi invece viene
riarrestato. Se nei due gruppi il riarresto non ha la stessa frequenza, le tre
richieste non si possono soddisfare tutte insieme, salvo casi limite come un
sistema che non dia mai un falso allarme. Non le mette d'accordo nemmeno un
codice migliore, se dà anche pochi falsi allarmi. Lo mostra l'esempio con due
gruppi di cento e duecento persone, nella
{doc}`sezione sull'equità </AIResponsabile/equita-e-bias>`.

`````

`````{tab} Superiore

Nello studio *Gender Shades*, sui tre prodotti valutati (di Microsoft, Face++
e IBM), l'errore nella classificazione del genere va dallo $0{,}0\%$ allo
$0{,}8\%$ per gli uomini dalla pelle chiara e dal $20{,}8\%$ al $34{,}7\%$ per
le donne dalla pelle scura {cite}`buolamwini2018gender`. I due valori citati
di solito, lo $0{,}8\%$ e il $34{,}7\%$, sono i massimi di due sistemi diversi;
all'interno di un solo sistema, Face++, il rapporto fra i due gruppi è di oltre
quaranta a uno ($34{,}5\%$ contro $0{,}8\%$).

Nell'inchiesta su COMPAS i punteggi da 5 in su contano come «alto rischio»; fra
gli imputati che non recidivavano, il tasso di **falsi positivi** (imputati
innocui etichettati ad alto rischio) era del $44{,}9\%$ per gli imputati neri e
del $23{,}5\%$ per i bianchi {cite}`angwin2016machine`.

Il caso COMPAS contiene però una sottigliezza, che si vede nella risposta
dell'azienda. Northpointe, che produceva il software (oggi Equivant), replicò
con un rapporto il cui titolo enuncia già l'argomento tecnico della disputa:
*COMPAS Risk Scales: Demonstrating Accuracy Equity and Predictive Parity*
{cite}`dieterich2016compas`. Il rapporto mostrava che, fra gli imputati
classificati ad alto rischio, la quota di chi veniva riarrestato era quasi la
stessa nei due gruppi. Entrambe le parti avevano ragione, e la divergenza fra
le loro misure dipende dai **tassi di base** (*base rates*), cioè dalla
frequenza dell'esito in ciascuna popolazione. Un teorema dimostra che, quando i
tassi di base dei due gruppi differiscono, la parità del valore predittivo
rivendicata dall'azienda e la parità di *entrambi* i tassi di errore, su cui
verteva la misura di ProPublica, non possono valere insieme
{cite}`chouldechova2017fair`. Si tratta di un vincolo aritmetico, che nemmeno
il codice migliore può aggirare.

Servono qui due avvertenze, che la sezione sull'equità svilupperà. La prima
riguarda i termini: «parità del valore predittivo» non è sinonimo di
«calibrazione», e i teoremi che si citano in questa materia sono tre e
affermano cose diverse. La seconda riguarda i dati: quei tassi di base sono
tassi di riarresto e non di reato, cioè proprio le grandezze su cui agisce il
bias di misura del registro degli arresti. In definitiva, «equo» non è una
parola con un'unica definizione tecnica.

`````

In Europa la reazione a questi problemi è stata anche normativa, e un episodio
riguarda da vicino l'Italia. Nel marzo del 2023 il Garante italiano per la
protezione dei dati personali è stato la prima autorità occidentale a bloccare
ChatGPT. Le contestazioni erano quattro. Le prime due riguardavano i dati:
agli utenti non era stato spiegato quali dati venissero raccolti, e mancava
una base giuridica (una ragione ammessa dalla legge) per usarli
nell'addestramento. La terza riguardava le risposte del sistema, che
attribuivano alle persone fatti non corrispondenti al vero; la quarta,
l'assenza di qualunque controllo sull'età di chi lo usava. Il servizio tornò
disponibile qualche settimana dopo, con una pagina che spiegava il trattamento
dei dati e un blocco all'iscrizione basato sull'età dichiarata.

Nel 2024 l'Unione Europea ha approvato l’**AI Act** {cite}`euaiact2024`, il
primo regolamento **orizzontale** al mondo sull'intelligenza artificiale.
Orizzontale vuol dire che vale per tutti i settori insieme, invece di prevedere
una regola per la sanità, una per le banche e una per i trasporti. L'idea su
cui si regge il regolamento è valutare anzitutto il *rischio* che ciascun
impiego comporta per le persone, più che la tecnologia in astratto. Questo
criterio funziona finché il sistema ha un impiego preciso. I modelli per
finalità generali, però, non hanno un impiego proprio, e per loro il
regolamento ha dovuto aggiungere un criterio diverso, la potenza del modello:
la {doc}`sezione su allineamento e governance
</AIResponsabile/allineamento-e-governance>` descrive in che modo. Con questo
regolamento l'AI responsabile smette di essere soltanto un tema da conferenza
accademica e diventa materia di diritto.

## Che cosa vuol dire «responsabile»

«AI responsabile» è un termine ombrello, che raccoglie diverse preoccupazioni,
distinte ma intrecciate fra loro.

- **Equità (*fairness*)**: il modello non deve svantaggiare sistematicamente
  gruppi di persone in base al genere, all'etnia, all'età o ad altre
  **caratteristiche protette**. L'espressione viene dal diritto e indica i
  tratti in base ai quali la legge vieta di discriminare. La protezione sta
  tutta nel divieto: la discriminazione può avvenire lo stesso. È il problema
  che accomuna COMPAS e *Gender Shades*.
- **Privacy**: i modelli si addestrano su dati, spesso personali, e proteggere
  questi dati significa impedire che un sistema riveli chi compariva fra gli
  esempi di addestramento. Un sistema può rivelarlo in due modi. Il primo è
  riprodurre alla lettera un indirizzo o un numero di telefono veri. Il secondo
  è più sottile: davanti a una persona che ha già visto, il modello risponde con
  una sicurezza insolita, e da quella sicurezza si capisce che la persona era
  nei dati. A volte questa informazione è già delicata di per sé («era fra i
  pazienti di quel reparto»).
- **Robustezza e sicurezza**: un modello dovrebbe comportarsi in modo
  prevedibile anche davanti a casi insoliti, o costruiti *apposta* per
  ingannarlo. Ingannarlo è sorprendentemente facile: si possono cambiare i
  colori di un'immagine così poco che l'occhio non se ne accorge, e ottenere che
  lo stesso programma che rispondeva «panda» risponda «gibbone». Le immagini
  modificate in questo modo si chiamano **esempi avversari** (*adversarial
  examples*).
- **Trasparenza**: la possibilità di spiegare *perché* un modello ha preso una
  certa decisione, che è lo scopo dell’{doc}`interpretabilità
  </Interpretabilita/overview>`. Per la trasparenza, però, la spiegazione ha un
  destinatario preciso: chi subisce la decisione o ne risponde. Gli serve per
  contestarla, per verificare che i fattori usati siano ammissibili e per
  stabilire a chi vada imputata.
- **Allineamento (*alignment*)**: fare in modo che il comportamento di un
  sistema corrisponda a ciò che intendeva chi lo usa, e non alla lettera delle
  istruzioni che gli ha dato. È il problema del genio della lampada, che
  esaudisce i desideri alla lettera: un sistema si dice *allineato* quando ciò
  che fa coincide con ciò che volevamo.
- **Governance**, che si potrebbe tradurre con «chi comanda e chi risponde»: le
  regole, le verifiche affidate a qualcuno diverso da chi ha costruito il
  sistema, le responsabilità legali. Chi controlla un modello prima che venga
  usato, e chi risponde dei danni quando sbaglia? L'AI Act risponde soprattutto
  alla prima domanda, con obblighi e sanzioni; il risarcimento dei danni resta
  affidato ad altre leggi.

[Nessuna di queste dimensioni si riduce a un numero da tenere
d'occhio]{.pt-matita}, e nessuna è garantita da uno strumento da installare,
perché sono tutte proprietà del *sistema nel suo contesto d'uso* e non del
solo codice.

Fra queste dimensioni manca la preoccupazione che viene in mente per prima
quando si sente parlare di «pericoli dell'intelligenza artificiale», quella dei
film. Secondo alcuni, un giorno una macchina molto più capace di noi potrebbe
sfuggirci di mano in modo irreparabile: è il cosiddetto **rischio
esistenziale**, e sulla sua probabilità le opinioni degli esperti vanno da «è
fantascienza» a «bisogna fermare tutto». Resta fuori dall'elenco, e non perché
la domanda sia sciocca: di quella probabilità non esiste una misura su cui gli
esperti concordino, mentre i danni di cui ci occupiamo si misurano già oggi, e
per loro esistono metriche e correzioni. La {doc}`sezione su allineamento e
governance </AIResponsabile/allineamento-e-governance>` riprende, a proposito
delle regole, il dibattito fra le due preoccupazioni, che è vivo e serio.

## Perché il tema esplode adesso

I pregiudizi dei sistemi automatici non sono una scoperta del 2016: già nel
1996 Batya Friedman e Helen Nissenbaum ne proponevano una classificazione
{cite}`friedman1996bias`. Da allora è cambiata la scala. All'epoca un sistema
sbagliato era un problema locale; oggi uno stesso modello prende (o
suggerisce) decisioni sul credito, sulla giustizia, sulla sanità e sul lavoro
di milioni di persone contemporaneamente. Spesso, inoltre, lo fa in modo
opaco, dietro un'interfaccia che restituisce soltanto il verdetto.

`````{tab} Elementare

Se sbagli una ricetta nella tua cucina, a cena rimedi con una pizza per
quattro. Se però la stessa ricetta sbagliata viene distribuita e cucinata lo
stesso giorno in diecimila mense, il piccolo errore diventa un disastro. Con i
modelli accade proprio questo: [un modello solo, addestrato una volta, viene
poi usato milioni di volte]{.pt-matita}. Un piccolo difetto, che in un singolo
caso passerebbe inosservato, ripetuto su tutta la popolazione diventa
un'ingiustizia su larga scala.

C'è poi un secondo problema: la ricetta delle mense non è opera di un cuoco,
ma è stata ricavata da diecimila cene osservate una per una. Chi osserva così
tante cene registra anche le abitudini che con il piatto non hanno niente a che
fare. Se in quelle cene quasi soltanto gli anziani ordinavano il pesce, la
regola che se ne ricava lega il pesce all'età di chi mangia, e quel legame
finisce nel piatto di tutti.

Infine, a differenza di un impiegato, a cui puoi chiedere «perché mi hai detto
di no?», molti modelli non sanno spiegare le proprie decisioni: sono scatole
che restituiscono un sì o un no, e nient'altro.

`````

`````{tab} Superiore

Tre cambiamenti quantitativi hanno reso il tema ineludibile.

1. Potenza. I modelli di grandi dimensioni, da centinaia di milioni di
   parametri in su, colgono nei dati regolarità sottili, comprese quelle che
   *vorremmo* non imparassero, come le correlazioni spurie fra caratteristiche
   protette ed esito. Il problema, tuttavia, non richiede modelli di queste
   dimensioni: il questionario di COMPAS ha 137 domande, a cui si risponde in
   parte interrogando l'imputato e in parte con dati tratti dal casellario
   giudiziario {cite}`angwin2016machine`, e già il punteggio che se ne ricava è
   bastato a produrre la disparità fra imputati neri e bianchi.
2. Diffusione. Lo stesso modello è messo a disposizione di un'intera
   popolazione, e [uno scarto sistematico, a differenza del rumore, non si
   annulla nella media al crescere dei casi, e i suoi effetti si
   accumulano]{.pt-matita}. Un *bias* con un effetto trascurabile sul singolo
   caso diventa così un effetto su interi gruppi sociali, proprio nei contesti
   (credito, giustizia, impiego, servizi essenziali) in cui ricadono molti
   degli usi che l'AI Act classifica come ad alto rischio {cite}`euaiact2024`.
3. Opacità. Le reti profonde raggiungono un'accuratezza elevata, ma dicono poco
   sul *perché* delle loro risposte: la funzione appresa è distribuita su
   milioni di pesi e non corrisponde a un ragionamento leggibile. Cresce così
   la distanza fra capacità predittiva e comprensibilità, la tensione che il
   capitolo sull'interpretabilità affronta direttamente.

`````

## Tre famiglie di danno

Tolta la trasparenza, a cui è dedicato il capitolo sull'interpretabilità, le
preoccupazioni dell'AI responsabile si raccolgono in tre famiglie, dalle più
visibili alle più strutturali: il modello che tratta peggio qualcuno, il
modello che si lascia spiare o ingannare, e il modello che fa quello che gli
abbiamo detto invece di quello che volevamo.

La prima famiglia riguarda l’equità e i *bias*, cioè i pregiudizi sistematici:
da dove nascono (dai dati, dalle etichette, dal modo in cui è stato scelto
l'obiettivo), come si *misurano* e quali tecniche cercano di ridurli, senza
l'illusione che esista una cura definitiva. Per misurarli bastano le quattro
caselle della matrice di confusione introdotta in {doc}`Valutare un
modello </MachineLearning/metriche>`: veri positivi, falsi positivi, falsi
negativi e veri negativi. L'unica differenza è che la tabella si compila
*separatamente per ogni gruppo di persone*, e poi le tabelle dei diversi gruppi
si confrontano. Se ne ricavano i tre numeri su cui si regge il discorso
sull'equità: quanti dei casi positivi il sistema riconosce (il tasso di veri
positivi), quanti allarmi dà per errore sui casi negativi (il tasso di falsi
positivi) e quanto spesso un suo «sì» è giusto (il valore predittivo positivo).

La seconda famiglia comprende privacy, robustezza e sicurezza, a cui sono
dedicate due sezioni. La prima sezione si chiede in che modo un modello possa,
senza volerlo, lasciar trapelare i dati su cui è stato addestrato, e in che
modo un avversario possa manipolarne l'input con perturbazioni impercettibili
(gli esempi avversari) per farlo sbagliare a comando. La seconda pone la stessa
domanda per i modelli di linguaggio, dove l'attacco è un testo che il modello
legge (per esempio una frase nascosta in una pagina web) ed esegue come se
venisse da chi lo ha costruito. Privacy e robustezza sono due aspetti di
un'unica domanda: quanto sa custodire un segreto un modello in uso nel mondo
reale, e quanto è facile farlo sbagliare?

La terza famiglia, infine, riguarda allineamento e governance. Per
l'allineamento la domanda è che cosa significhi chiedere a un sistema potente
di perseguire *ciò che intendiamo*, e non la lettera di un obiettivo
specificato male. Per la governance, la domanda è quale insieme di regole,
verifiche indipendenti (*audit*) e responsabilità, a partire dall'AI Act,
cerchi di mantenere questi sistemi entro limiti accettabili.

## Non solo un problema tecnico

Molte di queste domande non hanno una risposta puramente tecnica. Decidere
*quale* nozione di equità far valere, *quanto* rischio sia tollerabile e *chi*
ne risponda quando un modello danneggia qualcuno è una scelta sociale e
politica, che nessuna formula può compiere al posto nostro.

C'è poi una domanda che viene prima di tutte le altre, e che un capitolo
tecnico rischia di trascurare: chi ha deciso di adottare quel sistema, e per
risolvere quale problema. Quando un tribunale adotta un software di punteggi,
il problema che vuole risolvere riguarda spesso i tempi, i costi e la quantità
di fascicoli da smaltire, più che l'esigenza di decisioni più giuste. C'è anche
un vantaggio meno confessabile: davanti a un reclamo un numero si difende
meglio di una motivazione scritta, perché sembra non avere un autore. Per
questo «come rendo equo il modello?» non è sempre la prima domanda da porsi: a
volte viene prima «questo compito va affidato a un modello?», e la risposta
legittima può essere no. A questa domanda non si risponde con una metrica, ma
ignorarla significa dare per scontata proprio la decisione che ha causato tutto
il resto.

`````{tab} Elementare

Devi dividere una torta «in modo giusto». Puoi dare a tutti fette identiche,
oppure fette proporzionali a quanto ciascuno ha contribuito a comprarla, oppure
dare di più a chi ha più fame. Sono tre idee di giustizia ragionevoli, e
portano a tagli diversi; nessun coltello, per quanto affilato, sceglie da solo
quale delle tre sia quella corretta. I tagli sono diversi perché sono diverse le
persone al tavolo: se avessero contribuito tutte nella stessa misura e avessero
tutte la stessa fame, i tre tagli coinciderebbero e non ci sarebbe niente da
scegliere.

Con i modelli succede lo stesso, e la sezione sull'equità lo mostra con i
numeri. Possiamo pretendere che il modello sbagli nella stessa misura su ogni
gruppo, oppure che il suo «sì» valga lo stesso per tutti, cioè che quando dice
sì abbia ragione ugualmente spesso in ogni gruppo. Sono due richieste sensate,
e vorremmo soddisfarle entrambe. Se però ciò che il modello deve prevedere,
nei dati, capita più spesso in un gruppo che nell'altro, le due richieste
entrano in conflitto, e almeno in parte bisogna rinunciare a una delle due.
Anche quel «capita più spesso» è un
conteggio: lo si legge in un registro, e un registro può essere distorto come
quello degli arresti. [Decidere a quale richiesta rinunciare spetta alle
persone e non alla matematica]{.pt-matita}: la tecnica dice quali compromessi
esistono, ma sceglierli resta un atto di responsabilità umana.

`````

`````{tab} Superiore

Il problema della scelta fra nozioni di equità ammette una formulazione
rigorosa: è il risultato di impossibilità che già affiorava nel caso COMPAS.
Nella forma che serve qui, fissato un classificatore con punteggi di rischio,
consideriamo tre condizioni: la parità del valore predittivo (a parità di
predizione positiva, stessa probabilità reale dell'esito nei due gruppi), la
parità dei falsi positivi e la parità dei falsi negativi. Quando i tassi di
base dei gruppi differiscono, le tre condizioni non possono in generale valere
insieme, se non nei casi degeneri {cite}`chouldechova2017fair`. Il teorema
esclude la terna: dove due delle tre uguaglianze valgono, la terza viene meno.
Non garantisce però che si possa ottenere una coppia qualsiasi. La sezione
sull'equità mostra l'identità algebrica da cui il risultato discende, e lo
distingue dagli altri due enunciati che gli somigliano e con cui viene
regolarmente confuso.

[La scelta di *quale* criterio privilegiare non discende dai dati: è una
scelta normativa]{.pt-matita}. La statistica delimita lo spazio delle opzioni e
ne rende espliciti i costi; stabilire quale sia il compromesso «giusto» è
una questione di valori, che va posta apertamente e non nascosta dentro
una funzione obiettivo. Nemmeno le premesse del conflitto sono neutrali: i
tassi di base da cui dipende il teorema sono misure, e una misura può essere a
sua volta distorta.

`````

Ne segue un atteggiamento preciso: rigore tecnico dove la tecnica basta, e
scelte di valore dichiarate apertamente dove non basta.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un modello non è neutro: impara dagli esempi che gli diamo, e si porta dietro
  le distorsioni della storia che quegli esempi contengono. I due casi da
  tenere a mente sono il software dei tribunali americani, che etichettava «ad
  alto rischio» gli imputati neri innocui quasi il doppio delle volte rispetto
  ai bianchi, e i riconoscitori di volti. Questi ultimi sbagliavano in meno di
  un caso su cento con gli uomini dalla pelle chiara; con le donne dalla pelle
  scura l'errore andava, a seconda del sistema, da un caso su cinque a più di
  uno su tre.
- Il pregiudizio entra in un modello in due modi diversi, da tenere separati:
  perché di un gruppo ci sono pochi esempi, oppure perché i dati registrano una
  cosa diversa da quella che credevamo (nel registro c'è «arrestato», non «ha
  commesso un reato»).
- «AI responsabile» è un termine ombrello che raccoglie sei preoccupazioni:
  equità, privacy, robustezza e sicurezza, trasparenza, allineamento (che il
  sistema faccia quello che intendevamo, e non la lettera di quello che gli
  abbiamo detto) e regole.
- Il tema è urgente adesso per tre ragioni, che agiscono tutte insieme: i
  modelli imparano dai dati anche le abitudini che non c'entrano, un solo
  modello serve milioni di persone, e molti modelli non sanno spiegare perché
  hanno risposto in un certo modo.
- «Giusto» non ha un significato solo. Come per la torta da dividere, esistono
  più idee di equità, tutte ragionevoli, che spesso non si possono soddisfare
  insieme: quale pretendere è una scelta che spetta alle persone, non alla
  matematica.
- Prima ancora, qualcuno ha deciso di adottare quel sistema: chiedersi
  *perché* lo abbia fatto fa parte del mestiere.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un modello non è neutro: impara dai dati e ne eredita la storia, i punti
  ciechi e le disuguaglianze. I casi emblematici sono COMPAS (falsi positivi al
  $44{,}9\%$ contro il $23{,}5\%$) e *Gender Shades* (errore fino al
  $34{,}7\%$ sulle donne dalla pelle scura, contro un massimo dello $0{,}8\%$
  sugli uomini dalla pelle chiara).
- «AI responsabile» è un termine ombrello che comprende equità, privacy,
  robustezza e sicurezza, trasparenza (di cui l'interpretabilità è lo
  strumento), allineamento e governance.
- Il tema è urgente adesso per tre cambiamenti che agiscono insieme (modelli
  potenti, diffusi su un'intera popolazione, opachi), con effetti reali su
  credito, giustizia, sanità e lavoro, i settori di molti degli usi «ad alto
  rischio» dell’AI Act europeo del 2024.
- Più definizioni di equità sono matematicamente incompatibili quando i tassi
  di base (la frequenza dell'esito in ciascun gruppo) differiscono: la parità
  del valore predittivo, quella dei falsi positivi e quella dei falsi negativi,
  fuori dai casi degeneri, valgono al più due alla volta
  {cite}`chouldechova2017fair`. I tassi di base, a loro volta, sono grandezze
  *misurate*, e non sono date dalla natura.
- Per questo l'AI responsabile è anche una questione sociale e politica, e
  non soltanto tecnica: la matematica mostra i compromessi, ma sceglierli
  spetta a noi. La domanda che viene prima, *se* quel compito vada affidato a
  un modello, non è affatto tecnica.
```

`````

Il percorso comincia dall’{doc}`equità </AIResponsabile/equita-e-bias>`,
perché è la dimensione in cui il danno si misura con strumenti già noti. Le
sezioni successive cambiano oggetto ma conservano il metodo: dire quale
grandezza si misura, e per chi.
