---
titolo_ricerca: "Sistemi di raccomandazione: indovinare cosa ti piacerà"
descrizione: "Come funziona un sistema di raccomandazione, dal premio Netflix
  del 2006 ai dati che lasciamo: non il film più bello, ma quello adatto a te."
---
# Sistemi di Raccomandazione

```{image} ../figures/aperture/sistemi-raccomandazione.png
:class: pt-apertura only-light
:width: 100%
:alt: Una poltrona, e sopra una fila di cinque stelle: tre piene e due vuote.
```

```{image} ../figures/aperture/sistemi-raccomandazione-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Una poltrona, e sopra una fila di cinque stelle: tre piene e due vuote.
```

Un milione di dollari è il premio che Netflix, all'epoca un servizio di
noleggio di DVD per posta, mette in palio il 2 ottobre 2006: lo vincerà chi
riuscirà a migliorare del 10% Cinematch, il sistema di raccomandazione
dell'azienda.

Cinematch prevede quante stelle un utente darà a un film, e il miglioramento
del 10% riguarda la precisione di queste previsioni, misurata con la radice
dell'errore quadratico medio, l'RMSE (*root mean square error*):

$$
\mathrm{RMSE} = \sqrt{\frac{1}{|\mathcal{K}|}
\sum_{(u,i)\in\mathcal{K}} \big(r_{ui} - \hat{r}_{ui}\big)^2} ,
$$

dove $r_{ui}$ è il voto che l'utente $u$ ha dato al film $i$, $\hat{r}_{ui}$ è
la previsione e $\mathcal{K}$ è l'insieme dei voti su cui si misura l'errore.
Poiché ogni errore è elevato al quadrato, quelli grandi pesano più che in
proporzione. Ad esempio, con due previsioni sbagliate, una di 1 stella e
l'altra di 3, si ottiene $\sqrt{(1^2 + 3^2)/2} = \sqrt{5} \approx 2{,}24$, un
valore più alto della media semplice dei due errori, che sarebbe 2. La radice
riporta il risultato in stelle, la stessa unità dei voti. La {doc}`sezione
sulle metriche
</MachineLearning/metriche>` definisce questa misura per esteso. Misurato così,
l'errore di Cinematch vale $0{,}9525$ stelle: per migliorarlo del 10% bisogna
scendere a $0{,}8572$, la soglia che fa vincere il premio.

Per partecipare basta scaricare un dataset che all'epoca sembra sterminato:
poco più di 100 milioni di voti, da una a cinque stelle, dati da circa 480.000
utenti anonimi a 17.770 film. L'anonimato era però fragile, come racconta la
{doc}`sezione su privacy e robustezza </AIResponsabile/privacy-e-robustezza>`.
La gara diventa un caso mondiale, con migliaia di squadre, forum molto animati,
ricercatori universitari e ingegneri che passano le notti a limare i decimali
dell'errore.

Il regolamento non fissa una data di chiusura: la gara finirà quando qualcuno
avrà superato la soglia e, se nessuno ci riuscirà, andrà avanti almeno fino al 2
ottobre 2011. Anche la conclusione ha una regola precisa: quando una squadra
supera la soglia, tutte le squadre hanno ancora trenta giorni per consegnare, e
a parità di risultato vince chi ha consegnato per primo. La gara dura quasi tre
anni: solo il 21 settembre 2009 Netflix consegna l'assegno alla squadra
BellKor's Pragmatic Chaos, che chiude a $0{,}8567$ stelle, il 10,06% meglio di
Cinematch, e supera la soglia per un soffio. Il margine sui rivali è altrettanto
sottile: la squadra *The Ensemble* ha raggiunto lo stesso punteggio, ma ha
consegnato venti minuti più tardi.

La vicenda ha però un seguito ironico: la soluzione da un milione di dollari non
fu mai adottata così com'era. Era infatti un mosaico di oltre cento modelli
combinati, e Netflix scrisse che il guadagno di precisione misurato non
sembrava giustificare il lavoro di ingegneria necessario per portarla in
produzione, cioè per farla funzionare ogni giorno per i clienti veri
{cite}`amatriain2012beyond`. Intanto l'azienda stava passando dal noleggio di
DVD allo streaming, dove prevedere il voto in stelle conta meno che prevedere
che cosa guarderai stasera.

In produzione finirono invece i due modelli migliori della squadra che nel 2007
aveva vinto il primo premio intermedio, e nessuno dei due era nato per la gara.
Il primo è la macchina di Boltzmann ristretta, una rete neurale degli anni
Ottanta che Salakhutdinov, Mnih e Hinton applicarono ai voti di Netflix
{cite}`salakhutdinov2007restricted`; la {doc}`sezione sulle macchine di
Boltzmann </ModelliEnergia/boltzmann>` racconta com'è fatta. Il secondo è la
**fattorizzazione di matrici**, che qui fa da protagonista
{cite}`koren2009matrix`: approssima la matrice dei voti con il prodotto di due
matrici molto più piccole. Fu la gara a rendere popolare una delle procedure di
addestramento che si usano ancora oggi per la fattorizzazione: la discesa del
gradiente applicata ai soli voti noti, che Simon Funk descrisse in un post del
dicembre 2006 {cite}`funk2006netflix`.

In italiano la parola «raccomandazione» ha due significati, e uno è la
spintarella. Qui vale l'altro, quello del consiglio: un sistema di
raccomandazione è una macchina che dà consigli. Anche il primo significato,
però, non è del tutto fuori luogo: una macchina che decide che cosa vedi ti sta
servendo, o ti sta spingendo da qualche parte? La domanda torna alla fine, nella
sezione sulla {doc}`raccomandazione neurale
</SistemiRaccomandazione/raccomandazione-neurale>`.

## Non «qual è il film più bello», ma «quale piacerà a te»

Un motore di ricerca risponde a una domanda che fai tu, mentre un sistema di
raccomandazione risponde a una domanda che non hai fatto: *tra queste centomila
cose, quali conviene mostrarti?* A seconda del catalogo, quelle cose sono film,
canzoni, prodotti, articoli o video. Nel gergo del settore si chiamano tutte
**oggetti** (*item*), e negli esempi l'oggetto sarà spesso un film. Soprattutto,
a quella domanda [non esiste una risposta valida per tutti]{.pt-matita}.

`````{tab} Elementare

Chiedere «qual è il film più bello?» è come chiedere «qual è il piatto più
buono?». Una classifica unica, fatta con la media dei voti di tutti, accontenta
la maggioranza ma non entusiasma nessuno. Un buon libraio, invece, non ti
indica il libro più venduto: ti guarda, ricorda che cosa hai comprato l'ultima
volta e ti mette in mano un titolo che probabilmente piacerà *a te*. Un sistema
di raccomandazione prova a fare lo stesso lavoro su scala industriale, con
milioni di clienti, milioni di scaffali e un consiglio diverso per ciascuno. Di
quasi tutti i clienti, però, conosce pochissimi acquisti, e di quasi tutti gli
altri libri non sa se li gradirebbero.

`````

`````{tab} Superiore

Siano $\mathcal{U}$ l'insieme degli utenti e $\mathcal{I}$ l'insieme degli
oggetti (*item*: film, prodotti, brani, articoli). Un sistema di
raccomandazione stima una funzione di utilità $f:\mathcal{U}\times\mathcal{I}
\to \mathbb{R}$, che assegna a ogni coppia (utente, oggetto) un punteggio di
affinità, e restituisce a ciascun utente gli oggetti con i punteggi più alti.
Il risultato non è quindi una classifica globale, ma una famiglia di
classifiche personalizzate: la stessa $f$, valutata su utenti diversi, produce
ordinamenti diversi. Il problema di apprendimento consiste nello stimare $f$ a
partire dalle interazioni passate, che coprono una frazione minuscola di
$\mathcal{U}\times\mathcal{I}$.

`````

## Il carburante: quello che diciamo e quello che facciamo

Una macchina che consiglia impara soprattutto da ciò che le persone lasciano
dietro di sé. Ogni volta che qualcuno incontra un oggetto del catalogo e lascia
una traccia (un voto, un click, un acquisto, dieci minuti di visione, un brano
saltato), quella traccia si può registrare. Le tracce si chiamano
**interazioni** e sono di due tipi: quelle che lasciamo apposta per esprimere
un giudizio e quelle che ci sfuggono mentre facciamo altro. Nel primo caso si
parla di *feedback* **esplicito**, nel secondo di *feedback* **implicito**, e
da questa distinzione dipende il modo in cui si formula il problema.

`````{tab} Elementare

Il feedback esplicito è il giudizio che dichiari: le cinque stelle date a un
film, il pollice in su, la recensione. È un segnale chiaro ma raro: quante cose
hai guardato o comprato quest'anno, e quante ne hai *recensite*? Le poche stelle
che arrivano, inoltre, vengono quasi tutte dallo stesso tipo di spettatore. Voti
un film dopo averlo scelto, e l'hai scelto perché pensavi che ti sarebbe
piaciuto: chi legge quei voti legge quindi il parere di persone che partivano
ben disposte.

Il feedback implicito è tutto ciò che fai senza pensare di esprimere un
giudizio: i click, gli acquisti, i minuti di visione, i brani saltati dopo dieci
secondi. È abbondante (ogni azione ne produce) e per certi versi più sincero
delle dichiarazioni: puoi *dire* che ami i documentari, ma la tua cronologia
mostra che guardi serie poliziesche. Il suo difetto è l'ambiguità. Un click non
è una promozione (magari il film ti ha deluso), e un film ignorato non è una
bocciatura: forse non l'hai mai visto passare. Nei sistemi reali prevale il
feedback implicito, perché ce n'è tantissimo, ma la sua ambiguità impone più
cautela.

Con il feedback implicito cambia anche la domanda, perché non ci sono stelle da
prevedere. Le strade principali sono due. La prima segna ogni titolo con un sì o
con un no, guardato o non guardato, e si fida poco dei no e molto dei sì
ripetuti: una serie vista fino in fondo dice più di un click. La seconda
rinuncia al voto e decide soltanto quale titolo mettere in cima alla vetrina.

`````

`````{tab} Superiore

Il feedback esplicito produce una matrice di voti $\mathbf{R}$, con entrate
$r_{ui}$ su una scala ordinale (ad esempio $1$–$5$). È un segnale di alta
qualità ma estremamente scarso, e per di più **non mancante a caso** (*missing
not at random*) {cite}`marlin2009collaborative`: gli utenti votano soprattutto
ciò che hanno scelto di consumare, e le celle osservate sono quindi un campione
distorto.

Il feedback implicito produce invece eventi soltanto positivi (l'interazione c'è
stata), registrati come presenza, conteggio o durata: click, acquisti, minuti di
visione. La copertura è enormemente maggiore, ma manca un segnale negativo
esplicito, perché dall'assenza di interazione non si possono distinguere due
casi, «non gli piace» e «non l'ha mai visto». Di conseguenza cambia anche la
formulazione del problema.

Non c'è più un voto su cui fare regressione, e le formulazioni classiche sono
due. La prima fa regressione su una preferenza binaria, e pesa l'errore di
ciascuna coppia con una confidenza che cresce con le interazioni: è iALS
{cite}`hu2008collaborative`, descritto nella sezione sul {doc}`filtraggio
collaborativo
<filtraggio-collaborativo>`. La seconda impara un *ranking* da osservazioni
positive e coppie non osservate, come fa BPR {cite}`rendle2009bpr`.

Nei sistemi industriali il feedback implicito prevale per due ragioni: il
volume, maggiore di ordini di grandezza, e il fatto che misura il comportamento
effettivo, non quello dichiarato. Resta però il segnale più ambiguo dei due, e
la cautela che l'ambiguità impone non diminuisce con la quantità.

`````

## Un problema di machine learning anomalo

Visto da lontano, il problema sembra un normale apprendimento supervisionato,
con dati storici in ingresso e una predizione in uscita. Tre caratteristiche,
però, lo distinguono.

La prima riguarda i dati di partenza, cioè la **matrice dei voti**: una riga per
ogni utente, una colonna per ogni film e i voti nelle celle, come in
{numref}`fig-matrice-utenti-film`. La matrice contiene la stessa informazione
del grafo bipartito con cui si è chiuso il {doc}`capitolo sulle reti neurali su
grafo </GraphNeuralNetwork/overview>`, che ha gli utenti da una parte e i film
dall'altra: ogni arco del grafo corrisponde a una cella piena della matrice. Al
grafo si torna nella sezione sulla {doc}`raccomandazione neurale
<raccomandazione-neurale>`.

Questa matrice è quasi tutta vuota. Nel Netflix Prize i 100 milioni di voti
sembrano tanti, ma la tabella completa avrebbe $480.000 \times 17.770 \approx
8{,}5$ miliardi di celle. La frazione di celle piene si chiama **densità**, e
in quel dataset valeva l’1,2%: cento milioni su otto miliardi e mezzo. Nei
cataloghi industriali di oggi, che contengono milioni di oggetti, la densità
scende facilmente sotto lo 0,1%. Questo vuoto prende il nome di **sparsità**, e
raccomandare consiste nel prevedere il contenuto delle celle vuote, o almeno
l'ordine in cui metterle.

```{figure} ../figures/matrice-utenti-film.svg
:name: fig-matrice-utenti-film
:alt: Griglia di sei utenti per otto film in cui poche celle contengono un voto da uno a cinque e tutte le altre un punto interrogativo; una cella evidenziata in terracotta indica il voto da prevedere.
:width: 90%

La tabella dei voti: poche celle di cui conosciamo il voto (le cornici
distinguono i voti alti, 4 e 5, dai bassi), e in quattro celle su cinque un
punto interrogativo. Prevedere il valore di una cella vuota (qui, il voto di
Anna al film D) è il problema nella sua forma più semplice.
```

La seconda caratteristica è che non esiste una «risposta giusta» con cui
confrontare le previsioni. Un modello che riconosce le cifre scritte a mano si
può confrontare con l'etichetta vera, perché un'immagine o è un 7 o non lo è, e
qualcuno lo sa. Qui invece la domanda riguarda un fatto che non è avvenuto:
*se* ti avessimo mostrato quel film, ti sarebbe piaciuto? Una domanda di questo
tipo si dice controfattuale, e per la stragrande maggioranza delle coppie
utente-film non avrà mai una risposta osservata.

Per valutare un modello si usa allora un riferimento sostitutivo: si nasconde
una parte delle interazioni note e si controlla se il modello le ritrova. Anche
la scelta di *quale* parte nascondere influisce sul verdetto: nascondere
l'ultimo titolo che ciascun utente ha visto, oppure interazioni prese a caso,
può ribaltare la graduatoria fra due metodi {cite}`ji2023critical`. La
sezione sulla {doc}`raccomandazione neurale
</SistemiRaccomandazione/raccomandazione-neurale>` riprende questo punto quando
discute come si misura una classifica.

La terza caratteristica, la più insidiosa, è che [il sistema influenza i dati
che raccoglie]{.pt-matita}.

`````{tab} Elementare

Un cameriere consiglia quasi sempre gli stessi tre piatti, e dopo un mese i
piatti più ordinati del ristorante sono proprio quei tre. Se il ristoratore
guardasse le ordinazioni per capire che cosa piace ai clienti, concluderebbe
che quei tre sono i piatti preferiti. Sarebbe però una profezia che si
autoavvera: i clienti hanno scelto fra i piatti che il cameriere ha proposto, e
le ordinazioni del mese gli danno una ragione in più per riproporli. I sistemi
di raccomandazione vivono dentro questo circolo: ciò che mostri determina ciò
che viene cliccato, e ciò che viene cliccato determina ciò che mostrerai.

Il circolo si può attenuare, ma ogni rimedio ha un costo. Il primo è provare:
per sapere com'è il quarto piatto bisogna portarlo a qualcuno che non l'ha
chiesto, e quel cliente rischia di cenare peggio perché il ristorante aveva
bisogno di saperlo.

Il secondo è ripesare le ordinazioni a tavolino. Il risotto, proposto duecento
volte, è stato ordinato cinquanta volte: ha convinto un cliente su quattro. La
zuppa, proposta due volte, è stata ordinata una volta: ha convinto un cliente
su due. Se si contano le ordinazioni vince il risotto, cinquanta a uno, ma solo
perché il cameriere lo nomina quasi sempre. Ripesare vuol dire dare a ogni
ordinazione un peso tanto più piccolo quanto più spesso quel piatto veniva
proposto: le cinquanta ordinazioni del risotto valgono un duecentesimo l'una,
cioè un quarto in tutto, mentre l'unica ordinazione della zuppa vale un mezzo.
In testa passa così la zuppa, e la classifica diventa, in media, quella che si
sarebbe vista se il cameriere avesse proposto tutti i piatti allo stesso modo.

Ripesare ha però due debolezze. La prima è che un piatto mai nominato dal
cameriere resta a zero, e nessun peso può recuperarlo. La seconda è che la zuppa
sta in testa grazie a un cliente solo: se quell'unico cliente avesse scelto
altro, sarebbe in fondo. Per questo il calcolo si corregge in due modi: si
impedisce a qualunque ordinazione di pesare oltre una certa soglia, per quanto
di rado venisse proposto il suo piatto, oppure si divide per il totale dei pesi
invece che per il numero dei clienti, così che un colpo di fortuna isolato conti
meno. Infine, per fare questo calcolo bisogna sapere quante volte ogni piatto è
stato proposto, e qualcuno deve aver tenuto apposta quel registro.

`````

`````{tab} Superiore

I dati di addestramento non sono campionati dalla distribuzione «vera» delle
preferenze, ma filtrati dalla **politica di esposizione** del sistema stesso:
osserviamo interazioni solo sugli oggetti che il modello precedente ha deciso
di mostrare. Si forma così un circuito di retroazione (*feedback loop*): il
modello al tempo $t$ genera i dati con cui si addestra il modello al tempo
$t+1$, e le distorsioni possono amplificarsi invece di compensarsi in media. È
un caso particolarmente severo del *dataset shift* incontrato nella sezione
{doc}`Quando i dati cambiano </MachineLearning/dati-che-cambiano>`
{cite}`quinonero2009dataset`, con l'aggravante che qui è il sistema stesso a
produrre lo spostamento della distribuzione.

Le contromisure esistono, ma ciascuna ha un costo. L'esplorazione controllata
mostra a qualche utente oggetti che il modello non avrebbe scelto, ed è il
problema dei {doc}`bandit a più braccia </ReinforcementLearning/banditi>`. La
correzione per propensità ripesa invece i dati disponibili, e ha una forma
precisa. Siano $P_{ui}$ la probabilità che la coppia $(u,i)$ venga osservata
sotto la politica che ha raccolto i dati, $o_{ui} \in \{0,1\}$ l'indicatore di
osservazione e $\delta_{ui} = \ell(r_{ui}, \hat{r}_{ui})$ la perdita del modello
su quella coppia (ad esempio l'errore quadratico). Lo stimatore a propensità
inversa

$$
\hat{\mathcal{L}}_{\text{IPS}} = \frac{1}{|\mathcal{U}|\,|\mathcal{I}|}
\sum_{(u,i) \in \mathcal{U}\times\mathcal{I}}
o_{ui}\,\frac{\delta_{ui}}{P_{ui}} ,
$$

in cui $o_{ui}$ azzera gli addendi delle coppie non osservate, è non distorto
per la perdita media su *tutte* le coppie, osservate e non osservate: poiché
$\mathbb{E}[o_{ui}] = P_{ui}$, ogni addendo ha valore atteso $\delta_{ui}$. Il
risultato richiede due condizioni. La prima è che ogni coppia abbia $P_{ui}>0$,
perché una cella che la politica non mostra mai non si recupera con nessun
peso. La seconda è che le $P_{ui}$ siano quelle vere: con propensità stimate la
distorsione torna, nella misura dell'errore di stima
{cite}`schnabel2016recommendations`.

Lo svantaggio dello stimatore è la varianza, perché le coppie mostrate di rado
entrano nella somma con pesi enormi. I rimedi sono due, gli stessi
dell'importance sampling nei {doc}`metodi Monte Carlo
</ReinforcementLearning/monte-carlo>`. Il primo è lo stimatore autonormalizzato
(SNIPS)

$$
\hat{\mathcal{L}}_{\text{SNIPS}} =
\frac{\sum_{(u,i)} o_{ui}\,\delta_{ui}/P_{ui}}{\sum_{(u,i)} o_{ui}/P_{ui}} ,
$$

che corrisponde alla variante pesata di quella sezione. Il secondo è il
troncamento, che al posto di $P_{ui}$ usa $\max(P_{ui}, \tau)$ con una soglia
$\tau > 0$. Entrambi introducono una piccola distorsione e in compenso riducono
di molto la varianza.

`````

## Chiedere all'amico giusto

In questo capitolo il percorso va dall'idea classica a quella neurale. Comincia
dal filtraggio collaborativo, che rende calcolabile il consiglio chiesto
all'amico giusto. Una prima versione del metodo, detta a vicini, confronta
direttamente le righe della matrice dei voti, ma si arena sulle celle vuote.
Per superare l'ostacolo si riassumono ogni utente e ogni film in un vettore di
pochi numeri, un *embedding*, e si prevede il voto con il prodotto scalare dei
due vettori. È la fattorizzazione di matrici, che al Netflix Prize si dimostrò
superiore ai metodi a vicini e che in PyTorch si scrive in una ventina di
righe.

Poi entrano in gioco le reti neurali. Il prodotto scalare è un'operazione
elementare, fatta soltanto di moltiplicazioni e somme, e viene spontaneo
chiedersi se una rete neurale farebbe meglio. Nel filtraggio collaborativo puro,
però, un prodotto scalare ben tarato è difficile da battere, e la sezione sulla
raccomandazione neurale ne spiega le ragioni. Da lì il percorso torna al grafo
bipartito, dove consigliare vuol dire prevedere gli archi che mancano. Si passa
poi dal voto alla classifica: senza voti non si prevede un numero ma si mette in
ordine una lista, e per giudicare una lista serve un'altra misura. Segue il
ruolo della storia recente, cioè delle ultime scelte dell'utente. Il
capitolo si chiude con il funzionamento del sistema che ti consiglia i video e
con la domanda che gli sta sotto: quando un consiglio smette di essere un
consiglio?

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Consigliare è un compito diverso dal riconoscere: non esiste una risposta
  valida per tutti, e lo stesso sistema deve ordinare le cose in modo diverso
  per ogni persona.
- Il sistema impara dalle interazioni, che sono di due tipi. Quelle dichiarate
  (le stelle, il pollice in su) sono chiare ma rarissime, e per giunta arrivano
  quasi solo da chi ha scelto il film perché pensava che gli sarebbe
  piaciuto. Quelle lasciate senza pensarci (click, acquisti, minuti di visione)
  sono abbondanti ma ambigue, perché un titolo ignorato non è una bocciatura.
  Nei sistemi reali prevalgono le seconde.
- I dati di partenza formano una tabella quasi tutta vuota: nel Netflix Prize
  era piena all’1,2%, e nei cataloghi di oggi le celle piene scendono sotto lo
  0,1%. Consigliare vuol dire riempire quei vuoti in modo sensato.
- Non esiste una risposta giusta con cui confrontarsi: nessuno saprà mai se ti
  sarebbe piaciuto il film che non hai visto. Per valutare un modello si
  nasconde una parte di ciò che si sa, e poi si controlla se il modello la
  ritrova.
- Il sistema produce da sé i dati con cui impara: mostra ciò che ha scelto lui,
  e i click possono arrivare solo su ciò che ha mostrato. È il cameriere che
  consiglia quasi sempre gli stessi tre piatti, e da questo circolo un sistema
  di raccomandazione non esce mai del tutto. Lo si può attenuare, ma ogni
  rimedio ha un costo: per sapere com'è il quarto piatto bisogna portarlo a
  qualcuno che non l'ha chiesto; in alternativa si dà a ogni ordinazione un
  peso tanto più piccolo quanto più spesso quel piatto viene proposto, e per
  farlo qualcuno deve aver tenuto il registro delle proposte.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il problema consiste nel prevedere le preferenze mancanti nella matrice di
  interazione $\mathbf{R}$, utenti per oggetti, di cui si osserva una frazione
  minima: nel Netflix Prize l’1,2% delle celle, nei cataloghi industriali di
  oggi meno dello 0,1%. Questa scarsità di osservazioni si chiama sparsità e
  vincola quasi tutte le scelte che seguono.
- Il segnale è di due tipi. Il feedback esplicito è fatto di voti su una scala,
  cioè di un target continuo o ordinale su una matrice incompleta: è raro e non
  mancante a caso {cite}`marlin2009collaborative`, perché si vota soprattutto
  ciò che si è scelto di consumare. Il feedback implicito è fatto di click,
  acquisti e minuti di visione, cioè di dati binari, di conteggio o di durata:
  è abbondante ma privo di negativi certi, perché un oggetto mai mostrato non è
  un oggetto rifiutato. L'abbondanza non toglie l'ambiguità, e il feedback
  implicito va trattato con più cautela, non con meno.
- La verità di riferimento è controfattuale, e per la gran parte delle coppie
  non esisterà mai. La valutazione usa quindi un riferimento sostitutivo: si
  nascondono interazioni note e si verifica se il modello le ritrova. La scelta
  di *quale* parte nascondere può ribaltare la graduatoria fra due metodi
  {cite}`ji2023critical`.
- I dati non vengono dalla distribuzione vera delle preferenze, ma dalla
  politica di esposizione del sistema che li ha raccolti. Ne nasce un circuito
  di retroazione (*feedback loop*) che può amplificare le distorsioni invece di
  compensarle: è un caso severo di *dataset shift*, con l'aggravante di essere
  prodotto dal sistema stesso. Le contromisure esistono, e ciascuna ha un
  costo: l'esplorazione controllata rischia di dare a qualche utente consigli
  peggiori, mentre la correzione per propensità (IPS, o SNIPS, che ne riduce la
  varianza) richiede propensità note e positive.
```

`````

