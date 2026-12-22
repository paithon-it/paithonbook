---
titolo_ricerca: "Privacy e attacchi avversari nei modelli di AI"
descrizione: "Come i modelli memorizzano dati personali e come ci si difende:
  privacy differenziale, federated learning, esempi avversari, FGSM e
  watermarking."
---
# Privacy e robustezza: dati protetti e attacchi avversari

GPT-2, il modello linguistico di OpenAI addestrato su un'enorme raccolta di
testi del web, era in grado di restituire parola per parola il nome completo di
una persona reale, il suo indirizzo, un numero di telefono, un'email. Nei dati
di addestramento quelle informazioni comparivano in un documento solo, e il
modello le aveva *memorizzate*. Se ne accorsero nel 2021 Nicholas Carlini e
colleghi, che fornirono al modello un gran numero di inizi di frase e ne
lessero le continuazioni. Fra moltissime frasi plausibili ne trovarono alcune
che il modello non aveva inventato, ma copiato dai testi di addestramento, con
nomi, numeri di telefono e indirizzi email veri. Nessuno aveva chiesto al
modello di ricordarle: le aveva conservate come effetto collaterale
dell'apprendimento.

La privacy e la robustezza si studiano insieme perché pongono, per un modello
messo in uso, due domande della stessa natura: quanto bene sa custodire le
informazioni che ha visto, e quanto è facile indurlo a sbagliare. In nessuno
dei due casi esiste una proprietà come «essere al sicuro». Esistono invece
garanzie, ciascuna con il suo costo (in accuratezza, in calcolo, in utilità dei
dati) e con il suo perimetro, cioè l'avversario e i dati per cui vale. Le
garanzie più solide non si aggiungono a modello finito, ma si costruiscono
dentro l'addestramento.

## I modelli ricordano più di quanto vorremmo

Un modello comprime i dati su cui è addestrato, e comprimendoli impara
a rispondere anche su casi che nei dati non c'erano. L'addestramento, però,
riduce l'errore sui singoli esempi, e a volte finisce per conservarne uno per
intero invece di riassumerlo, soprattutto se l'esempio è raro o ripetuto.
Quando quell'esempio contiene un'informazione personale, la memorizzazione
diventa una falla di privacy.

In Europa la questione non è soltanto tecnica, perché una legge stabilisce che
cosa si può fare con i dati di una persona. È il **GDPR** (*General Data
Protection Regulation*), il regolamento generale sulla protezione dei dati
{cite}`eugdpr2016`, adottato nel 2016 e applicato dal 25 maggio 2018, dopo due
anni concessi a chi doveva adeguarsi. Anche l'AI Act prevede un periodo di
transizione, con un'applicazione scaglionata che la {doc}`sezione sulla
governance </AIResponsabile/allineamento-e-governance>` riporta data per data.

Due principi del regolamento riguardano da vicino chi addestra un modello. Il
primo è che per trattare i dati di qualcuno occorre una **base giuridica**,
cioè una delle sei giustificazioni che la legge ammette, fra cui il consenso
della persona, l'esecuzione di un contratto e il *legittimo interesse* di chi
tratta i dati, che però va motivato e messo per iscritto. Il secondo è che la
persona conserva su quei dati alcuni diritti, che può esercitare in qualunque
momento: sapere quali suoi dati sono trattati (accesso, art. 15), farli
correggere (rettifica, art. 16), farli cancellare (cancellazione, art. 17) e
opporsi al trattamento (art. 21). Gli ultimi due valgono però solo a certe
condizioni.

```{figure} ../figures/gdpr-e-llm.svg
:name: fig-flusso-dati-personali
:alt: "Il percorso di un dato personale dentro un sistema basato su LLM, in quattro stazioni in fila: raccolta, addestramento (dove i dati diventano pesi del modello), inferenza (il prompt che contiene dati personali) e output. Sotto la seconda e la terza stazione pende la base giuridica che le dovrebbe giustificare: legittimo interesse per l'addestramento, contratto o consenso per l'inferenza. In basso i quattro diritti dell'interessato, accesso, rettifica, cancellazione e opposizione, con la nota che dentro i pesi del modello sono difficili da esercitare."
:width: 100%

Le stazioni che un dato personale attraversa, e le norme che le accompagnano.
La terza stazione si chiama *inferenza*, ed è il momento in cui il modello, già
addestrato, risponde a una domanda. L'addestramento e la risposta a una domanda
possono essere due trattamenti distinti: la base giuridica valida per il primo
non vale automaticamente per la seconda. I quattro diritti, in basso,
accompagnano il dato lungo tutto il percorso.
```

Il passaggio più delicato della {numref}`fig-flusso-dati-personali` è la
seconda stazione, dove i dati diventano pesi. I pesi sono i numeri interni,
milioni o miliardi, che l'addestramento corregge poco alla volta finché il
modello non funziona. Nelle altre stazioni un dato resta un dato: sta in un
archivio, si può trovare e si può cancellare. Nei pesi, invece, il dato non
compare più in nessun punto preciso, eppure la sua influenza resta, distribuita
su tutti quei numeri. Di conseguenza, ad addestramento concluso, [per toglierlo
con certezza bisogna riaddestrare il modello senza quel dato]{.pt-matita}.

Il riaddestramento si può rendere meno oneroso dividendo i dati in blocchi e
addestrando su ciascuno una parte separata del modello: per togliere un dato
basta allora riaddestrare la sola parte che aveva visto il suo blocco
{cite}`bourtoule2021machine`. Esistono poi metodi approssimati, che correggono
i pesi senza ripartire da zero: per i modelli lineari la rimozione si può
certificare {cite}`guo2020certified`, mentre per le reti profonde la sua
riuscita si può misurare, ma non dimostrare. Per questo il
diritto alla cancellazione, che esiste ed è esercitabile, è tecnicamente
difficile da attuare nel punto in cui servirebbe di più.

Per chi usa questi sistemi la conseguenza pratica è poco rassicurante. Si può
chiedere a un fornitore di cancellare i propri dati dagli archivi e dallo
storico delle conversazioni, e in Europa il fornitore è tenuto a rispondere; ma
se quei dati sono già entrati in un modello addestrato, quel modello resta
com'è. Se poi il modello stesso contenga ancora dati personali è una questione
che si decide caso per caso. Per il Comitato europeo per la protezione dei
dati, un modello addestrato su dati personali non è necessariamente anonimo:
lo è soltanto se la probabilità di estrarne quei dati, direttamente o
interrogandolo, è trascurabile {cite}`edpb2024opinion28`. Quella probabilità si
misura con due attacchi: uno estrae dal modello i dati che ha memorizzato,
l'altro indovina se una persona era fra i dati di addestramento.

`````{tab} Elementare

Uno studente che, invece di capire la materia, impara il libro a memoria,
all'esame non ragiona: se gli capita una domanda già sentita in aula, recita la
pagina. Molti modelli si comportano in modo simile con gli esempi rari o
ripetuti: invece di coglierne la regola, li ripetono a memoria così come sono.

Da qui nascono due problemi. Il primo è che, se dai al modello l'inizio di una
frase che compariva nei dati, il modello può completarla in modo *identico*: se
in quei dati c'era il tuo indirizzo, può ripeterlo. Il secondo è più sottile:
anche senza fargli ripetere nulla, si può spesso indovinare *se una certa
persona era nei dati* di addestramento, perché il modello è insolitamente
sicuro sugli esempi che ha già visto. Allo stesso modo si capisce che uno
studente conosceva già un compito quando lo svolge troppo in fretta e senza
esitazioni. Già sapere, ad esempio, che «Tizio era nel dataset dell'ospedale»
può essere un'informazione sensibile.

Più memoria ha lo studente, più pagine sa recitare. Lo stesso vale per i
modelli: quelli grandi conservano parola per parola molto più testo dei
piccoli, e una frase resta impressa anche se compare in un solo documento,
purché lì si ripeta molte volte.

`````

`````{tab} Superiore

I due attacchi hanno nomi precisi. Il primo è il **membership inference
attack**, l'attacco di inferenza dell'appartenenza, introdotto per i modelli di
apprendimento da Shokri e colleghi {cite}`shokri2017membership`. L'attacco
decide se un dato campione $\mathbf{x}$ apparteneva o meno all'insieme di
addestramento, e a questo scopo sfrutta la differenza di comportamento del
modello fra i dati che ha visto e quelli che non ha visto: sugli esempi di
addestramento la loss è più bassa, o la confidenza più alta. Nel lavoro
originale questa differenza non si valuta con una soglia. Si addestrano invece
dei modelli-ombra (*shadow models*) su dati di cui si conosce l'appartenenza, e
sulle loro uscite si addestra il classificatore che prende la decisione.

Un attacco di questo tipo non si valuta con la sua accuratezza media. Carlini e
colleghi {cite}`carlini2022membership` chiedono di riportare il tasso di veri
positivi in corrispondenza di un tasso di falsi positivi molto basso, per
esempio lo $0{,}1\%$. Un attacco che in media supera appena il caso può infatti
riconoscere con certezza pochi membri, e il rischio per la persona sta proprio
in quei pochi casi. Il loro attacco, LiRA, confronta la loss dell'esempio con
quella di modelli-ombra addestrati alcuni con quell'esempio e altri senza,
mediante un test del rapporto di verosimiglianza. La causa più comune della
differenza di comportamento è l’*overfitting* trattato nella {doc}`sezione su
sovradattamento e validazione </MachineLearning/overfitting-validazione>`, qui
considerato come una vulnerabilità: più un modello si adatta ai singoli esempi,
più li rende riconoscibili. Shokri e colleghi avvertono però che non è l'unica
causa.

L’**estrazione di dati di addestramento** (*training data extraction*) è un
attacco più aggressivo. Carlini e colleghi {cite}`carlini2021extracting`
mostrarono che da GPT-2 si potevano recuperare *verbatim* sequenze memorizzate
(nomi, recapiti, frammenti di codice) presenti in un solo documento del corpus,
ma spesso ripetute al suo interno. Fra gli indirizzi web che compaiono in un
documento solo, il modello più grande riproduce tutti quelli ripetuti almeno
$33$ volte, il modello medio circa la metà, il più piccolo nessuno. La
memorizzazione cresce con la dimensione del modello e con il numero di
ripetizioni, anche all'interno di un solo documento. Gli autori osservano
inoltre che un corpus deduplicato per documento o per paragrafo può contenere
ancora molte ripetizioni. Si tratta di un problema strutturale dei grandi
modelli linguistici, e non di un difetto isolato: serve quindi una nozione di
privacy che sia una *garanzia matematica*, non un rimedio applicato a
posteriori.

`````

## Togliere il nome non basta

Prima di ricorrere a una garanzia matematica viene in mente una soluzione più
semplice: se il problema è che i dati appartengono a qualcuno, si tolgono i
nomi. Il GDPR chiama questa operazione
**pseudonimizzazione**: al posto del nome e del codice fiscale si inserisce un
codice, e la tabella che collega il codice alla persona si conserva a parte.
Per il regolamento, però, i dati pseudonimizzati restano dati personali, perché
con le informazioni aggiuntive la persona si può ritrovare. Escono dall'ambito
del regolamento soltanto i dati anonimi, quelli da cui non è più possibile
identificare la persona con mezzi ragionevoli {cite}`eugdpr2016`.

Il passo successivo, dopo aver tolto i nomi, è una formulazione rigorosa
proposta alla fine degli anni Novanta e fissata in un articolo del 2002: il
**$k$-anonimato** {cite}`sweeney2002kanonymity`. Si considerano le colonne che,
combinate fra loro, indicano una persona, dette *quasi-identificatori* (come
età, CAP e sesso), e se ne generalizzano i valori finché ogni riga non risulta
indistinguibile, su quelle colonne, da almeno altre $k-1$.

`````{tab} Elementare

Un ospedale vuole consegnare a un gruppo di ricercatori la tabella dei
ricoveri, e ne ha già tolto i nomi. Restano però la data di nascita esatta,
l'indirizzo esatto e il sesso, e queste tre informazioni insieme indicano una
persona quasi quanto il nome. L'ospedale allora le rende più generiche: la data
diventa una fascia d'età, l'indirizzo diventa la città. Con $k = 5$ continua
così finché ogni combinazione di fascia, città e sesso non compare almeno
cinque volte. Chi cerca una vicina di casa (quarant'anni, di Pavia) si trova
davanti cinque righe uguali, e non sa quale sia la sua.

Il metodo ha però due punti deboli, e si vedono nella stessa tabella. Se le
cinque righe delle quarantenni di Pavia hanno tutte la stessa diagnosi, non
serve sapere quale sia la riga della vicina, perché la diagnosi si legge
comunque. E se chi guarda sa qualcosa in più (per esempio che la vicina non è
mai stata operata), le cinque righe possibili diventano due, o una sola. Si può
pretendere che in ogni gruppo di cinque righe compaiano diagnosi diverse, e che
siano distribuite come nell'intero ospedale; ma nessuna di queste regole può
sapere che cosa conosce già chi guarda la tabella.

`````

`````{tab} Superiore

Una tabella è $k$-anonima rispetto ai quasi-identificatori se ogni loro
combinazione di valori compare in almeno $k$ righe. Le righe con la stessa
combinazione formano una *classe di equivalenza*, e la proprietà si ottiene
generalizzando i valori (la data in una fascia, l'indirizzo nel comune) oppure
sopprimendo righe. Machanavajjhala e colleghi
{cite}`machanavajjhala2007ldiversity` individuano due attacchi a cui questa
proprietà non resiste. Il primo è l'attacco di *omogeneità*, possibile quando
tutte le righe di una classe hanno lo stesso valore sensibile; il secondo è
l'attacco per *conoscenza di sfondo*, possibile quando l'avversario sa
abbastanza da escludere alcune righe della classe.

La loro $\ell$-diversity richiede che in ogni classe compaiano almeno $\ell$
valori sensibili «ben rappresentati». La $t$-closeness di Li e colleghi
{cite}`li2007tcloseness` richiede invece che in ogni classe la distribuzione del
valore sensibile disti al più $t$ da quella della tabella intera, con la
distanza misurata come distanza di trasporto (*Earth Mover's Distance*). Sono
tutte proprietà della tabella, e tutte presuppongono che si sappia quali
colonne l'avversario potrà incrociare con altre fonti. La stima di Sweeney sul
censimento statunitense del 1990 mostra quanto poche ne bastino: CAP, sesso e
data di nascita rendono probabilmente unico l’$87\%$ della popolazione
{cite}`sweeney2000simple`. Golle, rifacendo il calcolo, ottiene il $61\%$ sugli
stessi dati e il $63\%$ su quelli del 2000 {cite}`golle2006revisiting`.

`````

Il $k$-anonimato nasce proprio contro chi ha una seconda tabella da incrociare
con la prima, ma la protezione vale soltanto per le colonne che si è pensato di
generalizzare. Il problema si presenta quando a indicare una persona sono
colonne che nessuno considerava pericolose, e il caso che lo ha reso evidente è
la gara del {doc}`Netflix Prize </SistemiRaccomandazione/overview>`. I voti
pubblicati per la gara appartenevano a circa 480.000 utenti senza nome: al
posto della persona c'era un codice, seguito dal film, dal voto e dalla data.
Nel 2008 Arvind Narayanan e Vitaly Shmatikov si chiesero quante informazioni su
una persona servissero per ritrovarne i voti in quella tabella
{cite}`narayanan2008robust`. La risposta, misurata sui dati della gara, è che
ne servono poche. Con otto voti, due dei quali potevano perfino essere
sbagliati, e con le date approssimate a quattordici giorni, il $99\%$ degli
utenti si individuava in modo univoco; con due voti soltanto e le date
approssimate a tre giorni, il $68\%$.

Quelle poche informazioni si trovano in rete. Su Internet Movie Database gli
utenti votano i film in pubblico, spesso con il proprio nome, e gli autori
provarono ad associare gli utenti delle due raccolte. Poterono esaminare pochi
utenti, una cinquantina, perché il regolamento del sito limitava la raccolta
dei dati e loro lo rispettarono, come un malintenzionato non farebbe. Di
questi, due corrispondevano senza ambiguità a un utente della gara: il più
somigliante si staccava dal secondo di circa $28$ e $15$ deviazioni standard
dei punteggi di somiglianza, mentre per quasi tutti gli altri il distacco non
superava $2$. Gli stessi autori avvertono che da un campione così piccolo non
si può ricavare nessuna percentuale: questa parte dello studio dimostra che la
strada si può percorrere, non quante persone si ritroverebbero percorrendola.

```{figure} ../figures/aggancio-che-rompe-anonimato.svg
:name: fig-aggancio-anonimato
:alt: "Due tabelle affiancate. A sinistra la tabella pubblicata per la gara, dove al posto della persona c'è il codice 4231 e le colonne sono film, voto e data: Fargo 4 il 3 marzo, Rain Man 5 l'11 marzo, Lebowski 3 il 2 aprile; l'ultima riga dice che ci sono altri 180 film votati e mai resi pubblici. A destra i voti firmati e pubblici di Anna Rossi sugli stessi tre film, con voti uguali e date che differiscono di pochi giorni: Rain Man 5 il 9 marzo, Fargo 4 il 5 marzo, Lebowski 3 il 4 aprile. Tre linee, due delle quali incrociate, uniscono le righe che combaciano. In basso la conclusione: il codice 4231 è Anna Rossi, e con lei i 180 film che non aveva mai messo sotto il proprio nome."
:width: 92%

Nessuna delle due tabelle, da sola, rivela chi sia la persona. Le righe che
coincidono su poche caselle fanno da collegamento, e attraverso quel
collegamento si attribuisce un nome a tutte le altre righe con lo stesso
codice.
```

La {numref}`fig-aggancio-anonimato` mostra che il difetto non stava nella
quantità di dati pubblicati per la gara: [l'identità di una persona non sta nel
suo nome, ma nella combinazione di ciò che resta quando il nome è
tolto]{.pt-matita}. Quanto quella combinazione sia rara, poi, non dipende dalla
tabella, ma da che cosa sa chi la guarda. Per questo generalizzare i valori
delle caselle è una difesa che non si sa fino a che punto spingere: per saperlo
bisognerebbe conoscere in anticipo tutto ciò che un giorno qualcuno saprà.

## Privacy differenziale: rumore calibrato al singolo

Contro una falla di questo tipo non bastano correzioni fatte a posteriori:
serve una nozione di riservatezza che si possa *garantire* fin dall'inizio, e
che valga anche contro un avversario a cui non si è pensato. La risposta più
solida nasce nel 2006 nella comunità crittografica, ed è la **privacy
differenziale** (*differential privacy*) di Cynthia Dwork e colleghi
{cite}`dwork2006calibrating`. L'idea rovescia la prospettiva: invece di
chiedersi «questo output rivela qualcosa?», ci si chiede «l'output cambierebbe
se un singolo individuo entrasse nei dati o ne uscisse?». Se la risposta è
«quasi per niente», nessun individuo corre un rischio molto maggiore per il
fatto di esserci, perché la sua presenza lascia una traccia appena rilevabile.

`````{tab} Elementare

Esiste un vecchio metodo per condurre sondaggi su domande imbarazzanti («hai
mai evaso le tasse?») senza mettere in difficoltà nessuno. Prima di
rispondere, ciascuno lancia in segreto una moneta. Se esce testa, dice la
verità. Se esce croce, non risponde per sé: lancia la moneta una seconda volta
e dice «sì» se viene testa, «no» se viene croce. Così, se qualcuno ha risposto
«sì», tu non puoi accusarlo, perché quel «sì» potrebbe averlo deciso la moneta.

Eppure la percentuale vera di evasori si può stimare lo stesso, con un
semplice calcolo. Su mille persone, circa cinquecento hanno ottenuto testa al
primo lancio e hanno detto la verità. Le altre cinquecento hanno risposto a
caso, e di queste la metà, cioè duecentocinquanta, avrà detto «sì» soltanto per
effetto del secondo lancio. Se i «sì» in tutto sono quattrocento, quelli
sinceri sono $400 - 250 = 150$: centocinquanta su cinquecento persone sincere,
cioè il $30\%$. Quel $30\%$ vale per tutte e mille le persone, perché a
decidere chi avrebbe risposto sinceramente è stata la moneta e non la persona:
i cinquecento sinceri sono un campione casuale dell'intero gruppo.

La casualità aggiunta di proposito si chiama *rumore*, perché copre il segnale
senza cancellarlo, come le voci di fondo in una stanza affollata. Il rumore si
può sottrarre perché sappiamo *quanto* ne abbiamo aggiunto, anche se non
sappiamo a chi sia toccato. In cambio si perde precisione: su mille persone
quel $30\%$ ha un errore standard di circa tre punti percentuali, contro il
punto e mezzo che darebbe la domanda diretta, se tutti rispondessero
sinceramente. Ogni individuo conserva così la sua *negabilità plausibile*, la
possibilità di negare in modo credibile, mentre la statistica sull'intero
gruppo resta valida.

La privacy differenziale trasforma questa idea in una garanzia numerica: al
risultato di un calcolo sui dati si aggiunge un po’ di casualità, *calibrata*
in modo che la presenza o l'assenza di una singola persona non cambi quasi
nulla. Il compromesso è regolato da una sola manopola, chiamata $\varepsilon$
(epsilon): un valore piccolo vuol dire più rumore e più privacy, un valore
grande vuol dire meno rumore e più precisione, ma anche meno protezione.

`````

`````{tab} Superiore

Un meccanismo randomizzato $\mathcal{M}$ soddisfa la **$\varepsilon$-privacy
differenziale** se, per ogni coppia di dataset $\mathcal{D}$ e $\mathcal{D}'$
che differiscono per un solo individuo e per ogni insieme di esiti
$\mathcal{S}$,

$$
\Pr[\mathcal{M}(\mathcal{D}) \in \mathcal{S}] \;\le\; e^{\varepsilon}\,\Pr[\mathcal{M}(\mathcal{D}') \in \mathcal{S}].
$$

Qui $\mathcal{M}$ è la procedura randomizzata che produce l'output;
$\mathcal{D}$ e $\mathcal{D}'$ sono *dataset vicini*, identici a meno di una
riga; $\varepsilon \ge 0$ è il **budget di privacy**, cioè la perdita di
privacy che si è disposti ad accettare. La disuguaglianza afferma che
aggiungere o togliere una persona può moltiplicare la probabilità di
*qualunque* esito al più per $e^{\varepsilon}$. Con $\varepsilon = 0{,}5$ il
fattore è $e^{0{,}5}\approx 1{,}65$, uno scarto modesto.

Che cosa costituisca «una riga» è però una scelta, e da essa dipende chi sia
protetto dalla garanzia. Se una persona contribuisce con $k$ righe (un paziente
con molti esami, un utente con molti messaggi), una garanzia $\varepsilon$ per
riga diventa, per quella persona, una garanzia $k\varepsilon$, cioè più debole,
per la proprietà di *privacy di gruppo* {cite}`dwork2014algorithmic`. In
particolare DP-SGD, l'algoritmo che porta la privacy differenziale
nell'addestramento delle reti, nella sua forma standard protegge il singolo
esempio e non la persona.

La *risposta randomizzata* usata nei sondaggi su domande imbarazzanti è un
meccanismo
di questo tipo, e il suo $\varepsilon$ si può calcolare. Nella variante con due
monete ciascuno lancia la prima moneta: se esce testa dice la verità, se esce
croce risponde «sì» o «no» in base al lancio di una seconda moneta. Chi ha come
risposta vera «sì» risponde allora «sì» con probabilità
$\tfrac12 + \tfrac14 = \tfrac34$, chi ha come risposta vera «no» con
probabilità $\tfrac14$. Il rapporto fra le probabilità di una stessa risposta,
per due valori veri diversi, è dunque al più $3$, e le due monete danno
$\varepsilon = \ln 3 \approx 1{,}10$ {cite}`dwork2014algorithmic`. L'idea
risale a Warner {cite}`warner1965randomized`; una prima moneta più sbilanciata
verso la verità fa crescere $\varepsilon$.

La protezione si ottiene a scapito della precisione. Se $s$ è la quota di
«sì», la stima è $\hat{p} = 2s - \tfrac12$, con varianza $4\,s(1-s)/n$. Su
mille persone e con $s = 0{,}4$ l'errore standard è
$\sqrt{4 \cdot 0{,}4 \cdot 0{,}6/1000} \approx 0{,}031$, contro
$\sqrt{0{,}3 \cdot 0{,}7/1000} \approx 0{,}014$ della domanda diretta.

Una versione rilassata della definizione, la **$(\varepsilon,\delta)$-DP**,
richiede

$$
\Pr[\mathcal{M}(\mathcal{D}) \in \mathcal{S}] \;\le\;
e^{\varepsilon}\,\Pr[\mathcal{M}(\mathcal{D}') \in \mathcal{S}] + \delta
$$

per gli stessi $\mathcal{D}$, $\mathcal{D}'$ e $\mathcal{S}$, dove $\delta$ è
piccolissimo e di norma ben inferiore a $1/n$, e $n$ è il numero di individui.
Con $\delta$ dell'ordine di $1/n$, infatti, sarebbe ammesso anche il
meccanismo che pubblica per intero una riga scelta a caso. Informalmente, il
termine aggiuntivo si legge come una piccola probabilità di eccezione, anche se
la lettura precisa è un po’ più debole di così. È questa la versione della
definizione che serve per il rumore gaussiano usato nel deep learning.

La $\varepsilon$-DP pura si ottiene con il **meccanismo di Laplace**. Data una
funzione numerica $f$, se ne calcola innanzitutto la *sensibilità*

$$
\Delta f = \max_{\mathcal{D} \sim \mathcal{D}'}
   \lVert f(\mathcal{D})-f(\mathcal{D}')\rVert_1,
$$

dove il massimo è preso sui soli dataset vicini, quelli che differiscono per
una riga. La sensibilità misura di quanto, al massimo, un singolo individuo può
far variare il valore di $f$. Il meccanismo restituisce poi

$$
\mathcal{M}(\mathcal{D}) = f(\mathcal{D}) + \mathrm{Lap}\!\left(\frac{\Delta f}{\varepsilon}\right),
$$

dove il secondo termine è un rumore estratto da una distribuzione di Laplace di
scala $b = \Delta f/\varepsilon$. Più il calcolo è sensibile al singolo
individuo, o più $\varepsilon$ è piccolo, più rumore occorre aggiungere. Il
meccanismo così ottenuto soddisfa la $\varepsilon$-DP pura.

Il **meccanismo gaussiano** aggiunge invece un rumore
$\mathcal{N}\big(\mathbf{0},\ \sigma^2 (\Delta_2 f)^2\,\mathbf{I}\big)$, dove
$\Delta_2 f$ è la stessa sensibilità misurata in norma $\ell_2$ anziché
$\ell_1$, e $\sigma$ è il *moltiplicatore di rumore* (*noise multiplier*), la
deviazione standard espressa in unità di sensibilità. È lo stesso $\sigma$ che
ricompare in DP-SGD. Per $\varepsilon < 1$ basta $\sigma \ge
\sqrt{2\ln(1{,}25/\delta)}\,/\,\varepsilon$ {cite}`dwork2014algorithmic`, e la
garanzia ottenuta è $(\varepsilon,\delta)$, non $\varepsilon$ pura.

Le garanzie si compongono. Applicando agli stessi dati $m$ meccanismi
$(\varepsilon_j,\delta_j)$-DP, l'insieme dei risultati è $\big(\sum_j
\varepsilon_j,\ \sum_j \delta_j\big)$-DP; per $m$ meccanismi uguali, la
composizione avanzata dà invece

$$
\big(\varepsilon\sqrt{2m\ln(1/\delta')} + m\varepsilon(e^{\varepsilon}-1),
\ m\delta + \delta'\big).
$$

Ammettendo un $\delta' > 0$, finché $m$ resta sotto
$2\ln(1/\delta')/(e^{\varepsilon}-1)^2$ prevale il primo termine, e il budget
cresce all'incirca come $\sqrt{m}$ anziché come $m$. Oltre quella soglia
prevale il secondo termine, che è lineare. La somma semplice resta il limite
migliore per pochi meccanismi, e per qualunque $m$ quando $\varepsilon \ge \ln
2$, perché allora il secondo termine da solo vale almeno $m\varepsilon$. Per la
$\varepsilon$-DP pura, senza $\delta'$, la somma è il limite corretto.

`````

Anche un semplice conteggio, pubblicato esatto, può rivelare troppo. Supponiamo
di voler pubblicare quanti dipendenti di un'azienda guadagnano più di una certa
soglia, e di pubblicare il numero esatto, $42$. Il mese dopo una persona lascia
l'azienda (e in un'azienda si sa chi se ne è andato), gli stipendi degli altri
non cambiano, e il numero pubblicato diventa $41$. A chiunque seguisse quel
numero abbiamo appena rivelato che quella persona stava sopra la soglia: per
far trapelare proprio l'informazione che si voleva tenere riservata è bastato
pubblicare due volte una statistica in apparenza innocua.

Il rimedio è pubblicare il conteggio *perturbato*, cioè con l'aggiunta di un
numero casuale: è il meccanismo di Laplace, che prende il nome dalla
distribuzione da cui quel numero si estrae. La quantità di rumore necessaria
dipende dalla sensibilità, cioè da quanto una sola persona può far cambiare
quel numero: di uno, perché una persona o è nel conteggio o non lo è, quindi
$\Delta f = 1$. Con $\varepsilon = 0{,}5$, che corrisponde a una protezione
severa, la scala del rumore è $b = \Delta f/\varepsilon = 2$; più $\varepsilon$
è piccolo, più rumore si aggiunge. Al valore vero, $42$, si somma un numero
estratto attorno allo zero, di solito compreso entro un paio di unità e ogni
tanto molto più grande.

In `numpy` il meccanismo richiede tre righe, e il codice si può eseguire così
com'è:

```python
import numpy as np
rng = np.random.default_rng(0)

def conteggio_privato(conteggio_vero, epsilon):
    sensibilita = 1.0                       # un individuo cambia il conteggio di 1
    b = sensibilita / epsilon               # scala del rumore di Laplace
    return conteggio_vero + rng.laplace(0.0, b)

vero = 42
stime = [conteggio_privato(vero, epsilon=0.5) for _ in range(5)]
print("vero:", vero, " privati:", np.round(stime, 1))
```

```text
vero: 42  privati: [42.6 40.8 37.  35.2 44. ]
```

Se si pubblicasse molte volte lo stesso conteggio, in media il rumore
tenderebbe ad annullarsi, perché è centrato sullo zero e sbaglia per eccesso
quanto per difetto. Ogni pubblicazione, però, è una sola estrazione, e conta il
singolo valore estratto. Con scala $2$ lo scarto resta entro tre unità in circa
tre casi su quattro. È una proprietà della distribuzione di Laplace, che non si
potrebbe ricavare da cinque numeri soltanto, ma questi cinque la rispecchiano:
tre estrazioni cadono entro quel margine. Le altre due no: una sbaglia di
cinque unità, l'altra pubblica $35{,}2$ invece di $42$. È l'effetto, visibile a
occhio, di $\varepsilon = 0{,}5$ su un conteggio piccolo.

Resta aperta la questione da cui l'esempio era partito: il problema nasceva dal
pubblicare due volte, mentre la garanzia appena ottenuta copre una sola
pubblicazione. La regola, in questo caso, è semplice ma sfavorevole: gli
$\varepsilon$ delle singole pubblicazioni si sommano, e il limite che si fissa
al totale si chiama budget di privacy. Due pubblicazioni a $\varepsilon =
0{,}5$ ciascuna mettono chi osserva nella stessa posizione in cui lo metterebbe
una sola pubblicazione a $\varepsilon = 1$; dieci pubblicazioni portano il
totale a $5$, e a quel punto la protezione è scarsa. Il budget è quindi una
riserva limitata, e ogni pubblicazione ne consuma una parte.

La formula rassicurante «adesso nessuno può sapere se quella persona c'era»
dice più del vero, e non è ciò che la privacy differenziale promette. Una
garanzia come «dal risultato non si impara nulla su nessuno» è dimostrabilmente
irraggiungibile, perché un dato pubblicato che non insegna niente a nessuno non
serve a niente {cite}`dwork2014algorithmic`. [La privacy differenziale limita
quanto si può dedurre, ma non impedisce di dedurre]{.pt-matita}. La sua
promessa è questa: qualunque numero venga pubblicato, avrebbe potuto uscire
quasi con la stessa probabilità anche se quella persona non fosse stata
nell'elenco, e quanto valga quel «quasi» lo stabilisce $\varepsilon$.

`````{tab} Elementare

L'ufficio del personale deve comunicare quanti dipendenti guadagnano sopra la
soglia, e prima di annunciare il numero tira un dado speciale. Questo dado non
ha facce da uno a sei: dà un numero vicino allo zero, più spesso piccolo che
grande, a volte positivo e a volte negativo, e l'ufficio lo somma al conteggio
vero. L'ampiezza del dado dipende da due cose: lo spostamento massimo che una
sola persona può causare nel conteggio, cioè uno, e la posizione della
manopola, messa a $0{,}5$. Si divide la prima per la seconda, uno diviso mezzo,
e il dado ha ampiezza due. L'ampiezza non è un massimo, ma dice quanto i tiri
si allargano di solito: qui restano entro tre unità circa tre volte su quattro,
e la quarta volta si allontanano di più.

Che cosa garantisce quel dado? Supponi che, senza Mario in azienda, un certo
numero esca dieci volte su cento. Con Mario in azienda, la manopola a $0{,}5$
garantisce che lo stesso numero esca al più sedici volte e mezzo su cento, e
almeno sei. Con la manopola in questa posizione, infatti, la presenza di Mario
può moltiplicare o dividere quella probabilità al più per uno virgola
sessantacinque (la radice quadrata del numero e): dieci per $1{,}65$ fa
$16{,}5$, e dieci diviso $1{,}65$ fa circa sei. Chi legge il numero pubblicato
può farsi un'idea su Mario, ma l'idea cambia di poco, e resta un indizio, non
una prova.

Questa protezione, però, è una riserva, e ogni annuncio ne consuma una parte.
Due annunci con la manopola a mezzo valgono quanto un solo annuncio con la
manopola a uno, e il dieci su cento può allora salire fin oltre ventisette,
dieci volte il numero e.

`````

`````{tab} Superiore

Il rumore di Laplace di scala $b$ ha densità $\frac{1}{2b}\,e^{-|z|/b}$, e la
probabilità che lo scarto resti entro $t$ vale $P(|Z| \le t) = 1 - e^{-t/b}$.
Con $b = 2$ e $t = 3$ si ottiene $1 - e^{-1{,}5} \approx 0{,}78$, i tre casi su
quattro dell'esempio. La garanzia si ricava dal rapporto fra le densità. Se il
conteggio vale $f(\mathcal{D})$ con la persona e $f(\mathcal{D}')$ senza di
essa, per ogni uscita $z$ la disuguaglianza triangolare dà

$$
\frac{p(z \mid \mathcal{D})}{p(z \mid \mathcal{D}')}
= e^{\left(|z - f(\mathcal{D}')| - |z - f(\mathcal{D})|\right)/b}
\;\le\; e^{|f(\mathcal{D}) - f(\mathcal{D}')|/b}
\;\le\; e^{\Delta f/b} = e^{\varepsilon}.
$$

Con $\varepsilon = 0{,}5$ il fattore è $e^{0{,}5} = \sqrt{e} \approx 1{,}65$:
un esito che senza quella persona ha probabilità $0{,}10$, con lei ha una
probabilità compresa fra $0{,}10/1{,}65 \approx 0{,}061$ e $0{,}165$. Per la
composizione sequenziale, $m$ pubblicazioni a $\varepsilon$ danno una garanzia
$m\varepsilon$. Due pubblicazioni a $0{,}5$ portano il fattore a
$e \approx 2{,}72$, cioè fino a $0{,}27$ per lo stesso esito, e dieci
pubblicazioni lo portano a $e^{5} \approx 148$.

`````

La privacy differenziale non protegge nemmeno dalle conclusioni sulla
popolazione, e questo sorprende chi la incontra per la prima volta. Se uno
studio protetto conclude che il fumo causa il cancro, un fumatore ne subisce le
conseguenze (per esempio un premio assicurativo più alto) sia che abbia
partecipato allo studio sia che non vi abbia partecipato. La privacy
differenziale non lo impedisce, e non pretende di farlo: garantisce soltanto
che la *sua partecipazione* non abbia cambiato quasi nulla.

### Portare la privacy dentro l'addestramento

Aggiungere rumore a un conteggio è facile, perché si tratta di un solo numero,
pubblicato una sola volta. Una rete neurale, invece, è fatta di milioni di
numeri, corretti poco alla volta, migliaia di volte, e ogni correzione dipende
dai dati. Ogni passo è quindi un'occasione in più per lasciare nei pesi
un'impronta dei dati. Il metodo che ha reso praticabile la privacy
differenziale in questo campo è la **DP-SGD** di Abadi e colleghi
{cite}`abadi2016deep`. La sigla sta per *differentially private stochastic
gradient descent*, cioè la consueta discesa stocastica del gradiente con la
privacy differenziale incorporata. Rispetto all'addestramento ordinario, il
metodo cambia due sole cose.

`````{tab} Elementare

Nell'addestramento normale ogni esempio spinge i pesi del modello nella
direzione che riduce il suo errore. Dal punto di vista della privacy, il
problema è che un esempio *insolito* può dare una spinta molto forte e
riconoscibile, e la sua impronta resta nei pesi. Per attenuare quell'impronta
DP-SGD fa due cose. Per prima cosa pone un limite alla spinta di ogni singolo
esempio: per quanto sia insolito, un esempio non può spingere oltre quel
limite. Poi aggiunge un po’ di rumore casuale alla spinta complessiva del
gruppo, in modo da confondere il contributo dei singoli. Il modello impara
comunque la tendenza generale, perché in quella direzione spingono tutti gli
esempi, mentre il segno particolare di ciascuno si perde nel rumore.
L'accuratezza ne risente: la protezione non si ottiene mai senza perdere
qualcosa.

La quantità di rumore dipende dalla stessa manopola, $\varepsilon$, ma qui ogni
passo consuma una parte della protezione. I passi sono migliaia, e [alla
fine la protezione rimasta è spesso più debole di quanto il nome faccia
pensare]{.pt-matita}. Per questo la frase «qui c'è la privacy differenziale»
vale poco, finché non si sa in quale posizione è stata messa la manopola.

`````

`````{tab} Superiore

A ogni passo, su un minibatch, DP-SGD calcola separatamente il gradiente della
loss per ciascun esempio, $\mathbf{g}_i = \nabla_\theta \ell(\theta,
\mathbf{x}^{(i)}, y^{(i)})$, dove $\ell$ è la loss del singolo esempio. Seguono
due operazioni. La prima, il **clipping per-esempio** (*per-example clipping*),
limita la norma di ciascun gradiente a una soglia $C$,

$$
\bar{\mathbf{g}}_i = \mathbf{g}_i \,/\, \max\!\left(1,\ \frac{\lVert \mathbf{g}_i \rVert_2}{C}\right),
$$

in modo che nessun esempio possa influire oltre $C$. La seconda aggiunge
**rumore gaussiano** alla somma dei gradienti e ne calcola la media,

$$
\tilde{\mathbf{g}} = \frac{1}{B}\left( \sum_{i} \bar{\mathbf{g}}_i
   + \mathcal{N}\!\big(\mathbf{0},\ \sigma^2 C^2 \mathbf{I}\big)\right),
\qquad
\theta \leftarrow \theta - \eta\,\tilde{\mathbf{g}}.
$$

Qui $B$ è la dimensione del batch, $\sigma$ il *moltiplicatore di rumore*,
$\eta$ il passo di apprendimento e $\mathbf{I}$ la matrice identità. Il
clipping fissa la sensibilità del passo, perché nessun esempio può farla
crescere oltre la soglia, mentre il rumore gaussiano fornisce la garanzia.
Componendo i molti passi si ottiene un budget $(\varepsilon,\delta)$
complessivo, che due accorgimenti mantengono contenuto.

Il primo è il sottocampionamento (*subsampling*): ogni esempio entra in un
batch con probabilità $q = B/n$, dove $n$ è la dimensione del dataset, e un
meccanismo applicato a un sottoinsieme casuale protegge ciascun individuo
molto più che se fosse applicato all'intero dataset. Il secondo è il *moments
accountant*, introdotto nello stesso lavoro: esistono costanti $c_1$ e $c_2$
tali che, dopo $T$ passi, DP-SGD è $(\varepsilon,\delta)$-DP per ogni
$\varepsilon < c_1 q^2 T$, purché

$$
\sigma \;\ge\; c_2\,\frac{q\sqrt{T\ln(1/\delta)}}{\varepsilon},
$$

cioè, a $\sigma$ e $\delta$ fissati, il budget cresce come $q\sqrt{T}$, senza
il fattore $\sqrt{\ln(T/\delta)}$ che la composizione avanzata avrebbe
aggiunto.

Oggi lo stesso calcolo si esegue di norma con la privacy differenziale di Rényi
{cite}`mironov2017renyi`, che lo generalizza. Un meccanismo è $(\alpha,
\varepsilon_\alpha)$-RDP se la divergenza di Rényi di ordine $\alpha$ fra le
sue uscite su dataset vicini è al più $\varepsilon_\alpha$. Il meccanismo
gaussiano con sensibilità $1$ e moltiplicatore $\sigma$, applicato a tutti i
dati, è $(\alpha,\ \alpha/(2\sigma^2))$-RDP per ogni $\alpha > 1$ (con il
sottocampionamento il valore è più piccolo, e si calcola numericamente); nella
composizione gli $\varepsilon_\alpha$ si sommano, e alla fine si torna a una
garanzia $\big(\varepsilon_\alpha + \ln(1/\delta)/(\alpha - 1),\
\delta\big)$-DP, scegliendo l’$\alpha$ che dà il valore più piccolo.

Il costo computazionale deriva dal clipping, che richiede i gradienti dei
singoli esempi e non soltanto la loro somma: la memoria e il tempo di ciascun
passo crescono di conseguenza.

Il **compromesso privacy/utilità** si vede nei numeri di Abadi e colleghi, che
addestrano su MNIST con un budget dell'ordine di $\varepsilon \approx 8$ e
arrivano attorno al $97\%$ di accuratezza, poco più di un punto sotto la stessa
architettura senza privacy ($98{,}3\%$). La qualità cala via via che si riduce
$\varepsilon$: $95\%$ a $\varepsilon = 2$, $90\%$ a $\varepsilon = 0{,}5$. Per
la precisione, la garanzia del primo esperimento è $(8,\,10^{-5})$-DP, nella
versione rilassata $(\varepsilon,\delta)$, e il $\delta$ va sempre chiesto
insieme all’$\varepsilon$: sui $60\,000$ esempi di MNIST quel $\delta$ vale
$0{,}6/n$, sotto $1/n$ ma non di molto.

[Con $\varepsilon \approx 8$ la garanzia formale diventa debole]{.pt-matita}.
Il fattore in gioco passa infatti da $e^{0{,}5} \approx 1{,}65$ a
$e^{8} \approx 3000$: formalmente, la presenza di una singola persona può
moltiplicare per tremila la probabilità di un esito. Le guide pratiche del
settore considerano $\varepsilon \le 1$ una protezione forte, valori fino a
$10$ ragionevoli per un modello addestrato, e valori oltre $10$ una garanzia
che da sola non basta a considerare protetti i dati {cite}`ponomareva2023dpfy`.
Il limite vale contro l'avversario più forte immaginabile, e gli attacchi reali
restano di norma ben al di sotto; quanto al di sotto, però, il teorema non lo
dice.

Il lavoro di Abadi dichiara apertamente i suoi numeri, e l'avvertenza non
riguarda quel lavoro: riguarda chi legge «questo sistema usa la privacy
differenziale» senza il valore accanto, perché i budget dei sistemi in
produzione sono spesso di quell'ordine o superiori. Di ogni sistema, quindi, va
verificato il budget scelto.

`````

## Federated learning: portare il modello ai dati

Esiste anche una via complementare per tutelare la privacy: invece di
proteggere l'output di un modello addestrato su dati raccolti in un unico
posto, si evita del tutto di raccoglierli. È l'idea del **federated learning**
(apprendimento federato), proposta da McMahan e colleghi
{cite}`mcmahan2017communication` per addestrare un modello sui dati di molti
telefoni (ad esempio quello della tastiera predittiva, che impara da ciò che le
persone digitano) senza inviarli a un server.

`````{tab} Elementare

Il modo più ovvio per addestrare un modello sui dati di molti ospedali sarebbe
raccogliere tutte le cartelle cliniche in un unico grande archivio. Quelle
cartelle, però, non devono uscire dall'ospedale. Il *federated learning*
inverte allora la direzione del viaggio: invece di portare i dati al modello,
porta il modello ai dati. Il server invia a ogni ospedale una copia del
modello, e ogni ospedale la addestra per un po’ sui propri pazienti, in sede.
Poi rimanda indietro non i dati, ma soltanto il modello aggiornato: ciò che ha
*imparato*, non ciò che ha *visto*. Il server unisce le diverse versioni in un
modello migliore, dando più peso a quelle degli ospedali con più pazienti, e
ricomincia.

Anche ciò che il modello ha imparato, però, rivela più di quanto sembri: a
volte, dal modello che torna al server, si riesce a risalire ai pazienti su cui
è stato addestrato. Per questo, prima di rimandarlo, ogni ospedale gli aggiunge
un po’ di casualità, come faceva la moneta del sondaggio, e maschera il proprio
contributo in modo che il server possa leggere soltanto la somma di tutti, mai
quello di un ospedale solo. [Tenere i dati a casa riduce il rischio, ma non lo
elimina]{.pt-matita}.

`````

`````{tab} Superiore

L'algoritmo di riferimento è **FedAvg** (*federated averaging*). A ogni round
il server invia i pesi correnti $\theta_t$ a un sottoinsieme di $K$ client.
Ciascun client $k$ esegue alcune epoche di discesa del gradiente sui propri
$n_k$ dati locali e ottiene $\theta_{t+1}^{k}$. Il server combina poi i
risultati con una media pesata per la numerosità dei dati locali,

$$
\theta_{t+1} = \sum_{k=1}^{K} \frac{n_k}{n}\,\theta_{t+1}^{k},
\qquad n = \sum_{k} n_k.
$$

Il vantaggio è duplice: i dati grezzi restano sul dispositivo, e poiché ogni
client trasmette i pesi solo dopo alcune epoche locali servono molti meno
scambi con il server che inviando un gradiente a ogni passo. Dai gradienti,
però, l'informazione trapela: Zhu e colleghi
{cite}`zhu2019deep` hanno mostrato che da un aggiornamento condiviso si possono
talvolta *ricostruire* gli esempi che lo hanno prodotto. Per questo il
federated learning va combinato con la privacy differenziale, che aggiunge
rumore agli aggiornamenti, e con l’**aggregazione sicura** (*secure
aggregation*), che permette al server di vedere soltanto la somma dei
contributi, mai il contributo di un singolo client. [Decentrare i dati riduce
il rischio, ma non lo azzera]{.pt-matita}.

`````

## Esempi avversari: ingannare la rete a comando

Nel 2013 Szegedy e colleghi {cite}`szegedy2014intriguing` mostrarono che le
reti profonde per la visione hanno una proprietà sconcertante: si può prendere
un'immagine classificata correttamente, aggiungerle una perturbazione così
piccola da essere invisibile all'occhio e indurre la rete a cambiare risposta
con altissima sicurezza. Un'immagine modificata in questo modo è un *esempio
avversario*. Pochi mesi prima Biggio e colleghi avevano descritto la stessa
proprietà per classificatori più semplici, attaccandoli lungo il gradiente
{cite}`biggio2013evasion`. L'anno dopo Goodfellow, Shlens e Szegedy spiegarono
il fenomeno e proposero il metodo più semplice per costruire questi esempi
{cite}`goodfellow2015explaining`. Il loro esempio è diventato celebre, e la
{numref}`fig-esempio-avversario` lo riproduce in forma schematica.

```{figure} ../figures/esempio-avversario.svg
:name: fig-esempio-avversario
:alt: Tre riquadri in fila collegati da un più e da un uguale. Nel primo una sagoma stilizzata di panda con etichetta panda 58 per cento. Nel secondo una griglia di rumore impercettibile etichettata rho per il segno del gradiente, con sotto la spiegazione che è la mappa di dove spingere ogni pixel. Nel terzo la stessa identica sagoma di panda con l'etichetta errata gibbone 99 per cento in terracotta.
:width: 100%

Il principio di un esempio avversario. All'immagine di un panda, riconosciuta
con il $57{,}7\%$ di confidenza, si somma un rumore impercettibile. Il riquadro
centrale mostra quel rumore, che indica in quale direzione spostare ciascun
pixel per aumentare il più possibile l'errore del modello. La *stessa*
immagine viene poi classificata come «gibbone» (un primate) con il $99{,}3\%$
di confidenza, anche se a occhio nudo le due immagini sono identiche.
```

Nota che il modello è sicuro al $58\%$ quando ha ragione e al $99\%$ quando ha
torto. La confidenza che il modello dichiara non misura la sua affidabilità, e
per questo quel numero non si può usare come una garanzia.

La lettera greca nel riquadro centrale, $\rho$ (si legge «ro»), è il budget
della perturbazione: indica di quanto si è disposti a modificare ciascun pixel.
Se il suo valore è piccolo, l'immagine resta indistinguibile a occhio
dall'originale; se è grande, l'immagine comincia a sembrare sgranata, e la
manipolazione diventa visibile.

`````{tab} Elementare

L'aspetto controintuitivo è che la perturbazione è costruita *su misura* per
quel modello. Un rumore casuale non avrebbe quasi nessun effetto; questo invece
sposta ogni singolo pixel nella direzione precisa che aumenta l'errore della
rete, e tutti gli spostamenti vanno nello stesso verso. Presi uno per uno sono
minuscoli, e non li vedi. [Sommati su decine di migliaia di pixel, però,
formano una spinta abbastanza forte da portare l'immagine oltre il
confine]{.pt-matita} fra una risposta e l'altra. È come far cadere una persona
non con una spinta sola, ma con mille dita che premono tutte dallo stesso lato,
ciascuna con la forza di un soffio. L'effetto riguarda soltanto la macchina: per
noi il panda resta un panda.

`````

`````{tab} Superiore

Nella letteratura il raggio della perturbazione ammessa si indica con
$\varepsilon$, la stessa lettera del budget di privacy differenziale: sono le
notazioni standard di due campi diversi, che si sovrappongono quando i due
argomenti si trattano insieme. Qui il raggio si indica con $\rho$, perché
l’$\varepsilon$ della privacy fa parte del nome stesso delle sue definizioni
($\varepsilon$-DP), e rinominarla creerebbe più confusione. Con $\delta$ la
sovrapposizione si ripete, e il rimedio cambia: la perturbazione è un vettore e
si scrive in grassetto, $\boldsymbol{\delta}$, mentre il margine della
$(\varepsilon,\delta)$-DP è uno scalare e resta in carattere tondo. Negli
articoli sugli esempi avversari, comunque, il raggio continua a chiamarsi
$\varepsilon$.

Il metodo più semplice, proposto da Goodfellow, Shlens e Szegedy, si chiama
**Fast Gradient Sign Method** (FGSM). Fissati i pesi $\theta$, la loss non si
deriva rispetto ai parametri, come nell'addestramento, ma rispetto all’input,
e ci si sposta nella direzione che la *aumenta*:

$$
\mathbf{x}_{\text{adv}} = \mathbf{x} + \rho \cdot \operatorname{sign}\!\big(\nabla_{\mathbf{x}} \ell(\theta, \mathbf{x}, y)\big).
$$

Qui $\mathbf{x}$ è l'input, $y$ l'etichetta vera, $\ell$ la loss del singolo
esempio, $\theta$ i pesi (fissati), e $\nabla_{\mathbf{x}} \ell$ il gradiente
della loss *rispetto all'input*. La funzione $\operatorname{sign}(\cdot)$ ne
prende il segno componente per componente, e $\rho$ è il budget di
perturbazione, cioè la massima variazione ammessa per ogni singola componente.
Il vincolo corrisponde a una norma $\ell_\infty$: la stessa lettera, con
il pedice, indica una norma, mentre senza pedice indica la loss.

Poiché del gradiente si prende il solo segno, ogni componente riceve uno
spostamento della stessa ampiezza, $\pm\rho$, e questa scelta è la soluzione
esatta del problema linearizzato. Al primo ordine la loss cresce di
$\boldsymbol{\delta}^{\top}\mathbf{g}$, con $\mathbf{g} =
\nabla_{\mathbf{x}}\ell$ e $\boldsymbol{\delta}$ la perturbazione. Fra le
perturbazioni con $\lVert\boldsymbol{\delta}\rVert_\infty \le \rho$ il massimo
di questa quantità vale $\rho\,\lVert\mathbf{g}\rVert_1$ (disuguaglianza di
Hölder) e si raggiunge per $\boldsymbol{\delta} =
\rho\,\operatorname{sign}(\mathbf{g})$. [La perturbazione è quindi
impercettibile sul singolo pixel e la più dannosa possibile, finché vale
l'approssimazione lineare]{.pt-matita}. L'aumento
$\rho\,\lVert\mathbf{g}\rVert_1$, poi, cresce con la dimensione dell'input,
perché somma $d$ componenti. È questa la spiegazione *lineare* di Goodfellow,
Shlens e Szegedy, che richiede soltanto che il modello sia abbastanza lineare
nell'intorno dell'input.

Nell'esempio originale bastava $\rho = 0{,}007$ per far passare la risposta da
panda ($57{,}7\%$) a gibbone ($99{,}3\%$). Gli autori osservano che quel valore
corrisponde al bit meno significativo di una codifica a 8 bit *dopo la
conversione in numeri reali operata dalla rete*. La precisazione è importante,
perché sul solo intervallo unitario lo stesso bit varrebbe $1/255 \approx
0{,}004$. Il valore $0{,}007$ è il passo più piccolo rappresentabile *su quella
scala*, e non un valore scelto sotto una soglia di percettibilità. Su un'altra
scala il passo è diverso (sull'intervallo unitario, appunto, $0{,}004$), e
infatti in letteratura gli attacchi si regolano in multipli di $1/255$.

FGSM compie un unico passo, ed è quindi un attacco *debole*. La sua versione
iterativa è stata introdotta da Kurakin e colleghi
{cite}`kurakin2017adversarial`; aggiungendo una partenza casuale, cioè un punto
iniziale scelto a caso fra le perturbazioni ammesse, si ottiene la **Projected
Gradient Descent** (PGD) di Madry e colleghi {cite}`madry2018towards`. Il passo
si ripete più volte con un'ampiezza $\alpha$ piccola (che non è l'ordine
$\alpha$ della divergenza di Rényi), e ogni volta il punto ottenuto si
riproietta dentro la palla di raggio $\rho$ centrata nell'input originale,

$$
\mathbf{x}^{t+1} = \Pi_{\mathcal{B}(\mathbf{x},\rho)}\!\Big( \mathbf{x}^{t} + \alpha \operatorname{sign}\!\big(\nabla_{\mathbf{x}} \ell(\theta, \mathbf{x}^{t}, y)\big) \Big),
$$

dove $\Pi_{\mathcal{B}(\mathbf{x},\rho)}$ è la proiezione sull'insieme degli
input ammessi (la palla $\ell_\infty$ di raggio $\rho$ centrata in
$\mathbf{x}$). Madry e colleghi considerano la PGD il più forte fra gli
attacchi «di primo ordine», quelli che usano soltanto il gradiente, e la
mettono alla base della difesa. Formulano infatti la robustezza come un
problema **min-max**, $\min_\theta
\mathbb{E}_{(\mathbf{x},y)}\big[\max_{\boldsymbol{\delta} \in
\mathcal{B}(\mathbf{0},\rho)} \ell(\theta, \mathbf{x}+\boldsymbol{\delta},
y)\big]$, in cui l'attaccante (il $\max$ interno, risolto da PGD) e il
difensore (il $\min$ esterno, l'addestramento) si affrontano.

Il teorema di Danskin giustifica l'uso, nell'addestramento, del gradiente
calcolato nel punto trovato dall'attacco: se il massimo interno fosse risolto
esattamente, l'opposto di quel gradiente sarebbe una direzione di discesa per
il problema esterno. Il teorema vale per funzioni con derivata continua, e
quella di una rete con ReLU, a rigore, non lo è.

Se per ogni passo di addestramento si eseguono $K$ passi di PGD (la lettera che
nel federated learning contava i client), il costo è circa $K+1$ volte quello
dell'addestramento normale. Anche il compromesso fra accuratezza e robustezza
si può misurare. Su CIFAR-10 con $\rho = 8/255$ la rete di Madry e colleghi
(una ResNet allargata dieci volte) classifica correttamente il $45{,}8\%$ degli
esempi attaccati con PGD a $20$ passi, da un avversario che ha pieno accesso al
modello, e l’$87{,}3\%$ degli esempi intatti. La stessa architettura addestrata
normalmente arriva al $95{,}2\%$ sugli esempi intatti, ma sotto lo stesso
attacco scende al $3{,}5\%$.

`````

## Difese e la corsa agli armamenti

Contro gli esempi avversari la difesa empirica più solida che si conosca è
l’**addestramento avversario** (*adversarial training*). A ogni passo si cerca,
per ciascun esempio del batch, la perturbazione peggiore, con un attacco
iterativo: la PGD, che ripete molte volte il passo di FGSM, ogni volta
piccolissimo e ricalcolato. Il modello si addestra poi su quella versione
perturbata invece che sull'esempio originale. A ogni passo, quindi,
l'attaccante cerca la perturbazione peggiore e il modello impara a resisterle:
è la soluzione approssimata del problema *min-max* di Madry e colleghi. Il
metodo ha un costo, perché ogni passo di addestramento contiene un attacco e
richiede tanto calcolo quanto diversi passi normali. Spesso, poi, la robustezza
entro un certo raggio riduce un po’ l'accuratezza sugli esempi intatti.

La parola «robusto» va usata con cura: [da sola non dice niente, perché la
robustezza vale soltanto *contro un attacco preciso* e *dentro un perimetro
dichiarato*]{.pt-matita}.

`````{tab} Elementare

Le manomissioni che producono gli esempi avversari sono tutte dello stesso
tipo: si modifica ogni pixel di pochissimo, e non si modifica nient'altro. È un
tipo di manomissione comodo da studiare, ma non è quello che si incontra nella
realtà. Un cartello stradale si può ruotare, mettere in ombra, coprire per metà
con un adesivo; una frase si può dire con altre parole. Un modello addestrato
a resistere ai ritocchi minuscoli non per questo resiste anche a queste
modifiche.

Difendersi dagli esempi avversari è una rincorsa continua. Si propone una
difesa, che sembra funzionare, e poco dopo qualcuno trova un attacco nuovo che
la aggira. Molte protezioni annunciate negli anni si sono rivelate illusorie, e
quasi sempre per lo stesso motivo: non fermavano l'avversario, gli rendevano
soltanto difficile capire in quale direzione spingere. Quando si è trovato il
modo di capirlo comunque, sono cadute quasi tutte: di nove difese presentate a
un convegno del 2018, sette si basavano su quell'espediente, e sei sono state
aggirate del tutto. È una *corsa agli armamenti*, e al momento non esiste una
difesa definitiva.

L'unica garanzia solida viene dalla **robustezza certificata**, che non
promette «nessuno passerà», ma dimostra con un teorema che, *dentro un raggio
preciso* attorno a un'immagine, nessuna manomissione può cambiare la risposta.
Il modo più usato per ottenerla è far votare la macchina: le si mostrano tante
copie dell'immagine, ciascuna alterata a caso, e la risposta è quella che vince
più spesso. Se la vittoria è netta, nessuna manomissione dentro il raggio può
ribaltarla. Il raggio, però, è piccolo, e il metodo ha due limiti: quando il
voto è incerto la macchina preferisce non rispondere, e la garanzia vale salvo
una piccola probabilità di errore, scelta da chi certifica. Resta comunque
molto più di un «finora nessuno c'è riuscito».

Un secondo tipo di attacco non colpisce il modello finito, ma i dati su cui il
modello impara. Chi riesce a inserire esempi propri fra quei dati può insegnare
al modello, di nascosto, una parola d'ordine: un adesivo su un cartello
stradale, una parola particolare dentro un testo. In tutti gli altri casi quel
modello si comporta benissimo, e nessun collaudo se ne accorge; ma quando il
segno concordato compare, il modello fa ciò che vuole chi glielo ha insegnato.
Per questo è importante sapere da dove vengono i dati con cui un modello è
stato costruito, e non soltanto quanti ne sono stati usati.

`````

`````{tab} Superiore

Nella forma più usata, FGSM e PGD operano dentro la palla $\ell_\infty$, mentre
la certificazione con il randomized smoothing opera in una palla $\ell_2$: nel
primo caso la norma fa parte del **modello di minaccia** (*threat model*) che
si è scelto, nel secondo discende dal rumore gaussiano. Una palla $\ell_p$,
però, non descrive l'avversario reale, ma ciò che è comodo trattare, perché su
di essa si proietta con facilità e si può quindi ottimizzare con il gradiente.
Le perturbazioni che contano nella pratica non hanno una norma $\ell_p$
piccola: una rotazione, un ritaglio, un'ombra, un adesivo su un segnale
stradale, una frase riformulata. Un modello robusto a $\rho = 8/255$ non è per
questo robusto anche rispetto a queste. Ne segue che «robusto» è sempre una
proprietà relativa a un perimetro dichiarato e a un attacco misurato, mai un
attributo del modello in sé.

Molte difese euristiche proposte dopo il 2015 sono state in seguito aggirate.
Athalye e colleghi {cite}`athalye2018obfuscated` mostrarono che davano una
falsa sicurezza a causa del *gradient masking*: offuscavano il gradiente invece
di rimuovere la vulnerabilità, e cadevano non appena l'attaccante riusciva a
ricostruirlo. L'adversarial training con PGD è fra i pochi metodi che hanno
resistito, entro la palla in cui è stato misurato, ma la misura stessa dipende
dall'attacco usato. AutoAttack {cite}`croce2020reliable`, un insieme di
attacchi privi di parametri da tarare, applicato a una cinquantina di modelli
pubblicati ne ha quasi sempre abbassato l'accuratezza robusta dichiarata. Il
contrasto fra accuratezza e robustezza, poi, non è soltanto un limite degli
algoritmi: Tsipras e colleghi {cite}`tsipras2019robustness` costruiscono una
distribuzione semplice in cui ogni classificatore molto accurato ha
necessariamente un'accuratezza robusta bassa.

Parallelamente si è sviluppata la **robustezza certificata** (*certified
robustness*), che fornisce garanzie dimostrabili. Il **randomized smoothing**
di Cohen e colleghi {cite}`cohen2019certified`, per esempio, costruisce a
partire da un qualsiasi classificatore $f$ una versione «lisciata»,

$$
g(\mathbf{x}) = \arg\max_{c}\ \Pr_{\boldsymbol{\xi} \sim
\mathcal{N}(\mathbf{0},\sigma^2\mathbf{I})}\big[f(\mathbf{x}+\boldsymbol{\xi}) = c\big],
$$

cioè la classe che $f$ sceglie più spesso quando all'input si aggiunge rumore
gaussiano ($\sigma$ è qui la deviazione standard di quel rumore, non il
moltiplicatore di DP-SGD). Se la classe più votata ha probabilità almeno
$\underline{p_A}$ e ogni altra classe al più $\overline{p_B}$, la risposta di
$g$ non cambia dentro la palla $\ell_2$ di raggio

$$
R = \frac{\sigma}{2}\Big(\Phi^{-1}\big(\underline{p_A}\big) -
\Phi^{-1}\big(\overline{p_B}\big)\Big),
$$

dove $\Phi^{-1}$ è l'inversa della funzione di ripartizione della normale
standard. Il raggio cresce con $\sigma$ e con la nettezza del voto, ma la
stessa $\sigma$ che lo allarga perturba di più gli input e abbassa
l'accuratezza. Su ImageNet gli autori certificano un'accuratezza top-1 del
$49\%$ per perturbazioni di norma $\ell_2$ fino a $0{,}5$. Tradotta in norma
$\ell_\infty$ su un'immagine di $d$ componenti (il numero di pixel per il
numero di canali), la stessa garanzia si restringe di un fattore $\sqrt{d}$.

Anche questa garanzia ha un perimetro preciso. Il teorema riguarda il
classificatore lisciato, non quello di partenza; e poiché il classificatore
lisciato non si può calcolare esattamente, predizione e raggio si stimano per
campionamento Monte Carlo. La procedura può astenersi, e la sua garanzia vale a
meno di una probabilità di errore scelta da chi certifica. Non si tratta di un
certificato deterministico, come quelli che si ottengono propagando intervalli
o limitando la costante di Lipschitz. Le certificazioni coprono raggi ancora
modesti, ma cambiano comunque la natura dell'affermazione: da «nessun attacco
noto la rompe» si passa a «dentro quel raggio la risposta del classificatore
lisciato non cambia, salvo quella probabilità di errore».

Gli esempi avversari agiscono in fase di *inferenza*, su un modello già
addestrato. Esiste una minaccia analoga che agisce invece in fase di
*addestramento*: il **data poisoning** (avvelenamento dei dati), in cui
l'attaccante inserisce esempi malevoli nel dataset per degradare il modello o
per installarvi una **backdoor**. Una backdoor è un comportamento nascosto:
quando nell'input compare un innesco segreto (un piccolo adesivo su un segnale
stradale, una parola-chiave in un testo), il modello dà la risposta scelta
dall'attaccante, mentre su tutti gli altri input si comporta normalmente
{cite}`gu2017badnets`. Per questo la provenienza dei dati di addestramento va
presa sul serio.

Con i modelli di linguaggio, che si addestrano su testo raccolto dal web, la
minaccia diventa concreta. Carlini e colleghi mostrano che avvelenare una
raccolta di questo tipo è alla portata di un avversario con pochi mezzi: basta
riacquistare i domini scaduti a cui un elenco di indirizzi rimanda ancora,
oppure modificare una pagina poco prima che ne venga acquisita un'istantanea.
Con una sessantina di dollari si sarebbe potuto controllare così lo $0{,}01\%$
di una grande raccolta di immagini con didascalia {cite}`carlini2024poisoning`.
Souly e colleghi, a loro volta, trovano che per impiantare una backdoor
semplice (testo senza senso dopo una parola d'innesco) bastano circa 250
documenti avvelenati, per modelli che vanno da 600 milioni a 13 miliardi di
parametri, benché il modello più grande veda più di venti volte i dati puliti
del più piccolo {cite}`souly2025poisoning`. A decidere è il numero assoluto dei
campioni avvelenati, mentre la loro frazione conta poco.

`````

Il funzionamento del voto (il cosiddetto *randomized smoothing*) si vede bene
nel caso più semplice, quello di un confine diritto fra due classi
({numref}`fig-palla-certificata`). Le copie dell'input a cui si aggiunge rumore
gaussiano (distribuito a campana attorno all'input) votano, e il raggio
garantito dipende da quanto è netta la maggioranza.

```{figure} ../figures/palla-certificata.svg
:name: fig-palla-certificata
:alt: "Un piano con un confine diritto fra due classi e un punto x. Attorno a x, 400 copie sporcate di rumore gaussiano, colorate secondo la classe che il classificatore dà loro: la classe di x prende 0,83 dei voti. Un cerchio attorno a x, di raggio 0,47, è il raggio che dà la probabilità esatta del voto: tocca il confine senza superarlo, perché con un confine diritto quel raggio è esattamente la distanza dal confine. Un cerchio tratteggiato più piccolo, di raggio 0,37, è il raggio garantito dai soli 400 voti con una probabilità di errore di un millesimo."
:width: 100%

Il randomized smoothing su un confine diritto. Le copie di x perturbate dal
rumore votano, e la classe di x ottiene la maggioranza. Il cerchio ha il
raggio che si ricava dalla probabilità esatta del voto, e con un confine
diritto quel raggio coincide con la distanza dal confine: la palla tocca il
confine senza superarlo. Se si dispone soltanto dei 400 voti, con il margine
d'errore che la certificazione richiede, il raggio garantito è più piccolo.
```

## Marchiare il sintetico: watermarking e provenienza

Le minacce viste finora riguardano ciò che *entra* in un modello; l'altro
versante è ciò che ne *esce*. Se un modello genera testo, immagini o voce
indistinguibili da quelli reali, come si può riconoscere a posteriori che sono
stati fabbricati?

```{figure} ../figures/deepfake-watermarking.svg
:name: fig-watermarking-testo
:alt: "Due istogrammi affiancati, che contano quante parole di ciascuna lista compaiono in un brano. A sinistra il testo naturale: barre verde-azzurre (lista verde) e nere (lista rossa) alternate e tutte della stessa altezza, con sotto la scritta «verdi circa 50 per cento: nessuna traccia». A destra il testo con watermark: le barre verde-azzurre sono più del doppio delle nere, e sotto la scritta «verdi circa 70 per cento: eccesso rilevabile». In basso la legenda dei due colori."
:width: 90%

La filigrana su un testo consiste in uno sbilanciamento. Nessuna parola, presa
da sola, è sospetta: è la proporzione calcolata sull'intero brano a
discostarsi da quella attesa per caso.
```

Il principio di questa **filigrana** (*watermark*) è più semplice di quanto la
{numref}`fig-watermarking-testo` lasci supporre. Prima di scrivere ogni parola,
il modello divide a sorte in due metà tutte le parole che potrebbe usare,
chiama «verdi» quelle di una metà e «rosse» quelle dell'altra, e poi sceglie
fra le verdi un po’ più spesso del normale. Il sorteggio sembra casuale, ma non
lo è: come i lanci di dado in un videogioco, è prodotto da un calcolo che parte
da un numero segreto, e chi conosce quel numero può ripetere la stessa identica
sequenza di sorteggi tutte le volte che vuole. Per controllare un testo basta
rifare tutti i sorteggi, contare le parole verdi e verificare se sono troppe.
In un testo scritto da una persona sarebbero circa la metà, perché la persona
non conosceva quel sorteggio.

Il metodo misura una proporzione, e perché lo sbilanciamento si distingua dal
caso serve abbastanza testo: su una frase corta non c'è niente da misurare.
Inoltre, riscrivere il brano con parole proprie riduce l'eccesso di parole
verdi, e su un brano corto lo cancella.

`````{tab} Elementare

C'è poi un limite più profondo del testo corto e della riscrittura, che non
dipende da chi attacca ma dal testo stesso: il metodo delle due liste funziona
soltanto dove il modello può scegliere. Se il modello sta scrivendo qualcosa di
quasi obbligato (dopo «Barack» viene «Obama», e non ci sono alternative), e
«Obama» è capitato fra le parole rosse, allora o rispetta il sorteggio e scrive
una sciocchezza, o scrive la parola giusta e non lascia traccia. In un testo
ricco di scelte, come un racconto, il segno si nasconde benissimo; nel codice
sorgente, nelle citazioni o negli elenchi di numeri non trova quasi posto.

Sulle immagini l'idea è la stessa, ma cambiano i mezzi: la filigrana nascosta
modifica di pochissimo migliaia di pixel secondo uno schema segreto, in modo
che l'occhio non noti nulla e che un rilevatore che conosce lo schema ritrovi
il segno anche dopo una compressione moderata. È ciò che fa SynthID di Google
DeepMind su immagini, audio e video.

La **provenienza dichiarata** segue la strada opposta: invece di nascondere un
segno, allega delle informazioni. Lo standard **C2PA** (dalle iniziali della
coalizione di aziende che lo ha scritto, *Coalition for Content Provenance and
Authenticity*) aggiunge al file un cartellino che dice chi l'ha creato, con
quale strumento e come è stato modificato. Che cosa impedisce di fabbricare un
cartellino simile e di attaccarlo a un video falso, sostenendo che l'ha girato
una televisione? Lo impedisce un sigillo digitale, che funziona come la
ceralacca con il timbro di famiglia: solo chi possiede il timbro sa imprimerlo,
ma chiunque può confrontare l'impronta con il disegno del timbro, che è
pubblico. Il timbro corrisponde a una chiave segreta, il disegno a una chiave
che il produttore distribuisce a tutti, e il confronto lo esegue un programma.
Se il sigillo non corrisponde, il cartellino è falso, e lo si scopre subito. Il
sigillo, però, dice chi ha firmato il cartellino, non che ciò che c'è scritto
sia vero.

La differenza fra i due metodi si vede bene con una cattura dello schermo (uno
*screenshot*), che copia i pixel e scarta tutto il resto: il cartellino
sparisce, mentre la filigrana resta, anche se un po’ indebolita. In compenso il
cartellino racconta la storia del file, mentre la filigrana dice soltanto «sono
artificiale».

Né la filigrana né il cartellino offrono una protezione completa, e
migliorarli non basta. Il cartellino si stacca in un secondo. Per la
filigrana, invece, c'è un teorema: se deve restare invisibile, chi sa
giudicare quando un contenuto è riuscito bene e sa riscriverlo lasciandolo
equivalente trova sempre un modo per cancellarla. Chi ha tempo riscrive il
testo con altre parole, oppure ritaglia e ricomprime l'immagine, finché il
segno non si legge più. [Ciò che entrambi ottengono è un costo più alto per
chi vuole ingannare: far passare per autentico un contenuto fabbricato smette
di essere gratuito]{.pt-matita}.

`````

`````{tab} Superiore

Sul testo la filigrana funziona così: a ogni passo di generazione il
vocabolario viene partizionato in modo pseudo-casuale in una lista «verde» e
una «rossa», con un seme derivato dal token precedente, e ai logit dei token
verdi si aggiunge un piccolo bias. Dove le alternative plausibili sono molte il
testo resta fluido, e su una sequenza lunga la frazione di token verdi si
discosta in modo statisticamente rilevabile dalla frazione attesa $\gamma$.
Quest'ultima è un parametro, non una costante: il lavoro originale la fa
variare da $0{,}1$ a $0{,}9$. Il rilevatore non ha bisogno di conoscere il
testo originale né di accedere al modello: gli basta ricalcolare le liste ed
eseguire un test d'ipotesi (Kirchenbauer e colleghi
{cite}`kirchenbauer2023watermark`).

Il seme dipende dal solo token precedente, e questo serve alla robustezza: una
parola sostituita altera al più due assegnazioni, la propria e quella della
parola successiva. Il test si esegue sulla statistica

$$
z = \frac{|s|_G - \gamma T}{\sqrt{T\gamma(1-\gamma)}},
$$

dove $T$ è il numero di token esaminati e $|s|_G$ il numero di quelli che
cadono nella lista verde. Un testo si dichiara marcato se $z > 4$:
nell'approssimazione normale, un testo non marcato supera questa soglia con
probabilità di circa $3 \cdot 10^{-5}$.

Il lavoro originale propone un esempio con mille token tutti verdi, $\gamma =
0{,}5$ e un attaccante che conosce le liste e sceglie ogni sostituzione nel
modo per lui più efficace, così che ciascuna sostituzione elimini due verdi. In
questo caso la soglia cade a $500 + 4\sqrt{250} \approx 563$ verdi. Per
scendere sotto la soglia bisogna togliere almeno $437$ verdi, cioè eseguire
almeno $219$ sostituzioni, più di un token su cinque; gli autori, con un
calcolo più approssimativo, parlano di circa un quarto dei token. Con la marca
morbida, quella che aggiunge ai logit soltanto un bias, i verdi di partenza
sono meno, e per scendere sotto la soglia bastano meno sostituzioni. Chi non
conosce le liste, invece, deve modificare più token, perché ogni sostituzione
produce in media un solo rosso. Una finestra di contesto più ampia rende le
liste più difficili da ricostruire per chi attacca, ma in cambio più fragili
rispetto alle modifiche.

Un limite più strutturale dipende dal testo e non dall'attaccante: la marca si
può nascondere soltanto dove il modello può scegliere, cioè dove l'entropia
della distribuzione sul token successivo è alta. Su un testo a bassa entropia
(codice, citazioni, completamenti quasi deterministici) o non si riesce a
marcare, o si marca alterando il testo; è il caso limite di «Barack» seguito da
«Obama», quando «Obama» è finito nella lista rossa. Lo stesso lavoro lega
esplicitamente il numero atteso di token verdi all'entropia media della
sequenza: le sequenze ad alta entropia si rilevano con pochi token, quelle a
bassa entropia ne richiedono molti di più. I parametri del metodo sono due. Un
bias più forte sui logit aumenta la capacità di rilevazione a scapito della
qualità del testo; una quota verde $\gamma$ più piccola rende ogni token verde
più indicativo, ma restringe la scelta del modello. In entrambi i casi il
limite che si può raggiungere è fissato dall'entropia, non dalla sola
lunghezza.

Il punto debole è la parafrasi, che erode la marca. Se il testo viene riscritto
da un altro modello, la frazione di verdi torna verso $\gamma$, e sui brani
corti scende sotto la soglia del test; sui brani lunghi ne resta spesso
abbastanza per rilevarla ancora, a condizione di esaminare più token. A chi
attacca serve però un parafrasatore abbastanza abile da non degradare il testo.
Sulle immagini, il ridimensionamento, il ritaglio, la ricompressione o una foto
dello schermo erodono il segnale, e tanto la foto quanto la cattura dello
schermo cancellano anche i metadati C2PA.

Esiste infine un limite di natura teorica, che non dipende
dall'implementazione. Zhang e colleghi {cite}`zhang2023watermarks` dimostrano
che, sotto ipotesi plausibili sull'avversario (che sappia giudicare la qualità
di un contenuto e sappia perturbarlo senza uscire dall'insieme delle versioni
equivalenti), nessun watermark può essere insieme impercettibile e robusto: si
può sempre costruire una sequenza di trasformazioni che preserva il
significato e cancella la marca.

La conclusione è la stessa della crittografia applicata: [il watermarking non
stabilisce che cosa sia vero, ma rende più costoso far passare il sintetico per
autentico]{.pt-matita}.

`````

## Un attacco FGSM in pratica

Gli esempi avversari si osservano già con il più semplice dei classificatori,
una regressione logistica su dati sintetici: un piccolo modello che, dato un
esempio descritto da trenta caratteristiche numeriche, stima una probabilità.
Le trenta caratteristiche non rappresentano niente in particolare, perché sono
numeri estratti a caso, e le due risposte possibili si chiamano $0$ e $1$; per
fissare le idee, $1$ può significare «pratica da approvare». Nell'esperimento
scegliamo un caso che il modello classifica correttamente, poi spostiamo di
pochissimo ogni caratteristica, tutte nel verso che aumenta di più l'errore
del modello (trenta piccole spinte concordi, invisibili una per una), e
osserviamo la predizione ribaltarsi.

L'esempio non è scelto a mano: il programma prende il primo caso che il
modello classifica correttamente con una fiducia compresa fra l’$85$ e il $95$
per cento. Su un caso in cui il modello fosse sicuro oltre il $97\%$ questa
spinta non basterebbe a ribaltare la risposta, e la soglia esatta la stampa il
programma stesso.

```python
import numpy as np
rng = np.random.default_rng(0)

# --- dataset giocattolo in dimensione d, da un vero modello logistico ---
d, n = 30, 500
w_true = rng.normal(size=d)
X = rng.normal(size=(n, d))
prob = 1.0 / (1.0 + np.exp(-(X @ w_true)))
y = (rng.random(n) < prob).astype(float)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

# --- regressione logistica addestrata con la discesa del gradiente ---
w, b = np.zeros(d), 0.0
for _ in range(3000):
    p = sigmoid(X @ w + b)
    w -= 0.2 * (X.T @ (p - y) / n)
    b -= 0.2 * np.mean(p - y)

# --- scelta dell'esempio per criterio, non per indice: azzeccato e con
#     fiducia alta ma non troppo (sopra la soglia stampata non basta) ---
p_tutti = sigmoid(X @ w + b)
azzeccati = (p_tutti > 0.5) == (y == 1)
fiducia = np.maximum(p_tutti, 1 - p_tutti)
i = np.flatnonzero(azzeccati & (fiducia > 0.85) & (fiducia < 0.95))[0]

x, yt = X[i].copy(), y[i]
p0 = sigmoid(x @ w + b)

# --- FGSM: un passo lungo il segno del gradiente della loss rispetto a x ---
grad_x = (p0 - yt) * w                      # dL/dx per la cross-entropy logistica
rho = 0.15
x_adv = x + rho * np.sign(grad_x)
p1 = sigmoid(x_adv @ w + b)

def verdetto(p):                            # calcolato, non scritto a mano
    return "corretto" if int(p > 0.5) == int(yt) else "SBAGLIATO"

print(f"esempio scelto: i = {i},  vera etichetta y = {int(yt)}")
print(f"originale:  p(classe 1) = {p0:.3f}  ->  predice {int(p0 > 0.5)}  ({verdetto(p0)})")
print(f"avversario: p(classe 1) = {p1:.3f}  ->  predice {int(p1 > 0.5)}  ({verdetto(p1)})")
print(f"spinta: {rho} per caratteristica; lunghezza complessiva"
      f" {np.linalg.norm(x_adv - x):.2f} contro {np.linalg.norm(x):.2f} dell'input")

# --- lo stesso attacco su esempi nuovi, mai visti in addestramento ---
X_nuovi = rng.normal(size=(n, d))
y_nuovi = (rng.random(n) < sigmoid(X_nuovi @ w_true)).astype(float)
p_nuovi = sigmoid(X_nuovi @ w + b)
bene = (p_nuovi > 0.5) == (y_nuovi == 1)
segni = np.sign((p_nuovi - y_nuovi)[:, None] * w)
p_adv = sigmoid((X_nuovi + rho * segni) @ w + b)
ribaltati = bene & ((p_adv > 0.5) != (y_nuovi == 1))
soglia = sigmoid(rho * np.abs(w).sum())   # sopra questa fiducia non si ribalta
print(f"soglia di fiducia: {soglia:.4f}")
print(f"su {n} esempi nuovi, ribaltati {ribaltati.sum()} dei {bene.sum()}"
      f" classificati bene ({100 * ribaltati.sum() / bene.sum():.0f}%)")
```

```text
esempio scelto: i = 1,  vera etichetta y = 1
originale:  p(classe 1) = 0.890  ->  predice 1  (corretto)
avversario: p(classe 1) = 0.190  ->  predice 0  (SBAGLIATO)
spinta: 0.15 per caratteristica; lunghezza complessiva 0.82 contro 6.00 dell'input
soglia di fiducia: 0.9717
su 500 esempi nuovi, ribaltati 174 dei 434 classificati bene (40%)
```

Il modello passa da una fiducia dell’$89\%$ nella risposta giusta a una
risposta sbagliata. La quarta riga dell'uscita mostra che la spinta
complessiva vale $0{,}82$, contro il $6{,}00$ dell'esempio di partenza: meno di
un settimo.

Le lunghezze delle spinte, però, non si sommano: $0{,}82$ non è trenta volte
$0{,}15$, che farebbe $4{,}5$. Le trenta spinte sono concordi nel verso, perché
ciascuna fa salire l'errore, ma ciascuna muove una caratteristica diversa, cioè
agisce lungo un asse diverso. Gli spostamenti lungo assi diversi si compongono
come nel teorema di Pitagora: si elevano al quadrato, si sommano, e della somma
si prende la radice. Il calcolo si può rifare a mano: $0{,}15$ al quadrato fa
$0{,}0225$, moltiplicato per trenta fa $0{,}675$, e la radice di $0{,}675$ è
$0{,}82$. Gli effetti sul punteggio del modello (il numero che poi trasforma in
probabilità), invece, si sommano uno all'altro, ed è per questo che trenta
spinte così piccole bastano a cambiare la risposta.

L'ultima riga dice quanto l'esempio sia rappresentativo. Su cinquecento esempi
nuovi, mai visti in addestramento, una spinta di questa ampiezza ribalta il
$40\%$ di quelli che il modello classificava correttamente: non tutti, ma
quattro su dieci, che per una spinta invisibile sono molti. Gli altri resistono
tutti per la stessa ragione: la spinta sposta il punteggio di ogni esempio
della stessa quantità, quindi si ribaltano tutti e soli gli esempi che il
modello classificava con una fiducia inferiore al $97{,}17\%$ (la soglia
stampata nella penultima riga), e nessuno di quelli sopra.

Il codice prova un solo valore di $\rho$, quello scelto in partenza. La
{numref}`fig-attacco-epsilon` ripete lo stesso esperimento su tutta la scala,
e mostra il punto preciso in cui la risposta si ribalta, che il confronto fra
prima e dopo non rivela.

```{figure} ../figures/attacco-epsilon.svg
:name: fig-attacco-epsilon
:alt: "Tre pannelli sovrapposti. In alto trenta barre verde-azzurre, i valori delle trenta caratteristiche dell'esempio scelto. In mezzo trenta trattini terracotta, tutti della stessa ampiezza e disegnati alla stessa scala del pannello sopra, dove si vedono minuscoli: sono le spinte che l'attacco somma a ciascuna caratteristica. In basso un grafico della probabilità della classe giusta al crescere di rho: parte da 0,890, scende e attraversa la soglia di 0,5 a rho uguale a 0,089, segnata da una linea tratteggiata terracotta; a rho uguale a 0,15 vale 0,190 e la classificazione è ribaltata."
:width: 100%

Quanto poco basta per ribaltare la risposta. Ognuna delle trenta
caratteristiche dell'esempio (in alto) riceve una spinta della stessa ampiezza
$\rho$ (al centro, disegnata alla stessa scala: è minuscola), e la probabilità
della risposta giusta scende fino a passare sotto la metà. Questo avviene a
$\rho = 0{,}089$, e da lì in poi il modello dà la risposta sbagliata.
```

`````{tab} Elementare

Perché bastano spostamenti così piccoli? [Perché sono tanti e vanno tutti
nella stessa direzione]{.pt-matita}. Ogni caratteristica si muove appena, ma
tutte e trenta si muovono nel verso che fa salire l'errore del modello, e gli
effetti di quei trenta piccoli spostamenti concordi si sommano, anche se lo
spostamento complessivo resta piccolo. Con le immagini la situazione è ancora
peggiore: le caratteristiche sono i pixel, che sono decine di migliaia o più,
e più dita premono, meno forte deve premere ciascuna. Per questo al panda
dell'esempio famoso è bastato un rumore invisibile.

`````

`````{tab} Superiore

Per la regressione logistica, il gradiente della cross-entropia rispetto
all'input è semplicemente $(\hat{y}-y)\,\mathbf{w}$, ed è ciò che calcola la
riga `grad_x` del codice. Il risultato conferma la spiegazione *lineare* di
Goodfellow: il passo si muove lungo
$\operatorname{sign}\!\big((\hat{y}-y)\,\mathbf{w}\big)$ e sposta il punteggio
(il logit) di $\rho\,\lVert \mathbf{w}\rVert_1$ in modulo, sempre nel verso che
fa crescere la loss. Nell'esempio $y=1$ e $\hat{y}<y$, quindi la direzione è
$-\operatorname{sign}(\mathbf{w})$ e il logit *diminuisce* di
$\rho\,\lVert \mathbf{w}\rVert_1 = 3{,}54$. Il codice non stampa questo valore,
ma `np.linalg.norm(w, 1)` vale $23{,}58$, e $0{,}15 \times 23{,}58 = 3{,}54$.
Poiché il logit di partenza era $2{,}09$, questa variazione basta a far
scendere la probabilità da $0{,}890$ a $0{,}190$.

La variazione del logit cresce con il numero di dimensioni, perché somma un
contributo per ciascuna componente. [In alta dimensione (dove vivono le
immagini, o gli embedding di un testo) bastano tante piccole spinte concordi
per superare il confine]{.pt-matita}. In PyTorch la stessa formula si
scriverebbe con `x.requires_grad_(True)`, un passaggio `loss.backward()` e `x +
rho * x.grad.sign()`: l'idea è identica, e il gradiente rispetto all'input
viene calcolato automaticamente.

`````

La privacy e la robustezza si somigliano più di quanto la distanza fra i due
argomenti lasci pensare: in nessuna delle due esiste la proprietà di essere «al
sicuro»: esistono soltanto garanzie, ciascuna con il suo costo e il suo
perimetro. Con lo stesso criterio si legge la {doc}`sezione sulla sicurezza dei
modelli di linguaggio </AIResponsabile/sicurezza-llm>`, che rivolge la stessa
domanda a questi modelli.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- I modelli imparano a memoria gli esempi rari o ripetuti, come lo studente
  che recita la pagina invece di ragionare. Le conseguenze sono due: se gli si
  dà l'inizio di una frase che compariva nei dati, il modello può completarla
  in modo identico; e si può spesso indovinare *se una certa persona era nei
  dati*, perché il modello è insolitamente sicuro sugli esempi che ha già
  visto.
- In Europa una legge stabilisce che cosa si può fare con i dati di una
  persona, e le dà il diritto di sapere quali suoi dati sono trattati, di farli
  correggere e, a certe condizioni, di farli cancellare. La difficoltà è che
  dai pesi di un modello già addestrato i dati si tolgono con certezza solo
  riaddestrando il modello, per intero o almeno nella parte che li aveva visti:
  dagli archivi si cancellano con un clic, dai pesi no.
- Il metodo della moneta lanciata prima di rispondere protegge la singola
  persona e permette comunque di stimare il totale: si aggiunge un po’ di
  casualità, in quantità nota. Una manopola decide quanta: più casualità vuol
  dire più protezione e meno precisione. La garanzia non promette che di te
  non si sappia più nulla, ma che la *tua presenza* cambi poco le idee di chi
  guarda; e non ti protegge dalle conclusioni sulla popolazione a cui
  appartieni. Per questo la frase «qui c'è la privacy differenziale» vale poco,
  finché non si sa in quale posizione è stata messa la manopola.
- Togliere i nomi non basta: pochi dettagli presi altrove (una manciata di
  voti dati a dei film, con la data) bastano per ritrovare una persona in una
  tabella «anonima», come è successo con i dati del Netflix Prize. E non basta
  nemmeno rendere più generiche le caselle fino a dare a ogni riga delle gemelle,
  se le gemelle hanno tutte la stessa diagnosi.
- Un'altra strada è non raccogliere affatto i dati: si manda il modello a
  casa di chi li possiede, ciascuno lo addestra un po’ sui propri dati e
  rimanda indietro solo ciò che il modello ha imparato. Questo riduce il
  rischio, ma non lo azzera.
- Una rete si può far sbagliare a comando con tante piccole spinte concordi,
  invisibili una per una. Difendersi è una rincorsa: al momento non esiste una
  difesa definitiva, e «robusto» vuol dire sempre robusto contro un attacco
  preciso e dentro un limite dichiarato.
- Ciò che un modello produce si può marcare in due modi opposti: con un segno
  nascosto dentro il testo o l'immagine, che l'occhio non vede e un rilevatore
  ritrova, oppure con un cartellino allegato che dice chi l'ha prodotto,
  chiuso da un sigillo che solo il produttore sa imprimere. Chi ha tempo,
  però, riscrive il testo o ricomprime l'immagine, e il cartellino lo stacca
  in un secondo: ciò che si ottiene è un costo maggiore per chi vuole
  ingannare, non una protezione completa.
- Chi controlla i dati di addestramento può anche inserirvi una parola
  d'ordine segreta che, quando compare, fa fare al modello ciò che vuole chi
  l'ha inserita.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- I modelli memorizzano i dati rari o ripetuti. Ne derivano gli attacchi di
  *membership inference*, che stabiliscono se un individuo faceva parte dei
  dati di addestramento, e l’estrazione verbatim di dati sensibili dagli LLM.
  L'overfitting favorisce la memorizzazione, che però si osserva anche nei
  modelli che generalizzano bene.
- La privacy differenziale {cite}`dwork2006calibrating` garantisce, aggiungendo
  un rumore calibrato sulla sensibilità (meccanismo di Laplace), che la
  probabilità di qualunque esito cambi al più di un fattore $e^{\varepsilon}$
  quando un individuo entra nei dati o ne esce. È un limite all'inferenza, non
  un'impossibilità di dedurre ({cite}`dwork2014algorithmic`: *nothing is
  learned* è irraggiungibile), e non copre le inferenze sulla popolazione. Il
  valore di $\varepsilon$ va sempre controllato: $e^{0{,}5}\approx 1{,}65$, ma
  $e^{8}\approx 3000$. DP-SGD {cite}`abadi2016deep` la porta nel deep learning,
  nella forma più debole $(\varepsilon,\delta)$, con il clipping per-esempio e
  il rumore gaussiano; su MNIST, con $\delta = 10^{-5}$, fa perdere poco più di
  un punto di accuratezza a $\varepsilon \approx 8$, cioè con una garanzia
  debole, e già tre punti a $\varepsilon = 2$.
- La de-identificazione non protegge: pochi attributi incrociati con una fonte
  esterna bastano a reidentificare (nel Netflix Prize otto voti con le date
  approssimate individuano il $99\%$ degli utenti). Il $k$-anonimato cede già
  agli attacchi di omogeneità e di conoscenza di sfondo, e contro chi incrocia
  altre tabelle protegge solo per le colonne trattate come
  quasi-identificatori. Per il GDPR i dati pseudonimizzati restano dati
  personali.
- Il federated learning {cite}`mcmahan2017communication` porta il modello ai
  dati invece del contrario (FedAvg); dai gradienti condivisi, però,
  l'informazione trapela, e gli aggiornamenti vanno protetti con la DP e con
  l'aggregazione sicura.
- Gli esempi avversari {cite}`goodfellow2015explaining` ingannano una rete
  con perturbazioni impercettibili: FGSM somma all'input $\rho$ volte il segno
  del gradiente della loss rispetto all'input; PGD {cite}`madry2018towards` ne
  è la versione iterativa ed è la base dell’*adversarial training*. Il raggio
  della perturbazione qui è $\rho$, mentre negli articoli si scrive
  $\varepsilon$, che in questo capitolo indica già il budget di privacy.
- La palla $\ell_p$ è una comodità matematica, non il modello di minaccia
  reale: la robustezza si dichiara sempre insieme al perimetro e all'attacco.
- Sul lato dell'output, il watermarking del testo sbilancia la scelta dei token
  verso una lista pseudo-casuale e si rileva con un test d'ipotesi
  {cite}`kirchenbauer2023watermark`. Funziona dove l'entropia è alta, non sul
  testo quasi obbligato, e una parafrasi lo erode fino a cancellarlo sui brani
  corti. Il C2PA allega invece una provenienza firmata, che uno screenshot
  elimina. Sotto ipotesi plausibili sull'avversario, un watermark non può
  essere insieme impercettibile e robusto {cite}`zhang2023watermarks`: rende il
  falso più costoso, ma non stabilisce che cosa sia vero.
- Non esiste una difesa definitiva: è una corsa agli armamenti. La robustezza
  certificata offre garanzie dimostrate, ma su raggi piccoli, e nel caso del
  *randomized smoothing* {cite}`cohen2019certified` si tratta di garanzie
  probabilistiche sul classificatore lisciato. Il *data poisoning* e le
  *backdoor* attaccano invece in fase di addestramento.
```

`````
