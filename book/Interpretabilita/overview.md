---
titolo_ricerca: "Interpretabilità: aprire la scatola nera dei modelli"
descrizione: "Perché spiegare un modello e non solo usarlo: una mappa dei
  metodi, i modelli trasparenti, il rischio di spiegazioni false e la strada
  verso i circuiti."
---
# Aprire la scatola nera

```{image} ../figures/aperture/interpretabilita.png
:class: pt-apertura only-light
:width: 100%
:alt: Un lupo sulla neve, e una lente d'ingrandimento che esamina la neve invece del lupo.
```

```{image} ../figures/aperture/interpretabilita-scura.png
:class: pt-apertura only-dark
:width: 100%
:alt: Un lupo sulla neve, e una lente d'ingrandimento che esamina la neve invece del lupo.
```

Nel 2016 tre ricercatori dell'Università di Washington, Marco Tulio Ribeiro,
Sameer Singh e Carlos Guestrin, costruirono di proposito un programma truccato.
Il programma doveva guardare una fotografia e dire se ritraeva un husky o un
lupo. Nessuno gli aveva spiegato a parole come distinguerli: lo aveva imparato
da solo, esaminando fotografie su cui qualcuno aveva già scritto la risposta
giusta. Era un classificatore semplice, del tipo descritto nel
{doc}`capitolo sul machine learning </MachineLearning/overview>`. Stava sopra
una rete per immagini che altri avevano già addestrato e che restava
invariata: dalle fotografie imparava soltanto il classificatore in cima.

Il trucco stava nelle fotografie usate per l'addestramento. Erano soltanto
venti, poche di proposito, e scelte a mano in modo che tutti i lupi
comparissero su uno sfondo innevato, mentre nessun husky era fotografato sulla
neve. Come i ricercatori si aspettavano, il modello imparò una scorciatoia
(«c'è neve → lupo») che con l'animale non aveva nulla a che fare: sembrava
riconoscere i canidi, e in realtà riconosceva la neve.

La parte interessante dell'esperimento venne dopo. I tre ricercatori
mostrarono dieci risposte del modello, errori compresi, a ventisette studenti
di dottorato e di laurea magistrale che avevano già seguito un corso di machine
learning, e chiesero loro se si fidassero del programma e su quali basi
pensassero che decidesse. Con le sole risposte sotto gli occhi, dieci studenti
su ventisette dissero di fidarsi, e meno della metà sospettò il ruolo della
neve.

A quel punto i ricercatori mostrarono agli studenti le *spiegazioni*: sopra
ogni fotografia erano evidenziate a colori le porzioni di immagine su cui la
risposta si era basata. Con le spiegazioni sotto gli occhi l'inganno venne
scoperto: gli studenti che si fidavano scesero a tre, e venticinque studenti su
ventisette indicarono la neve {cite}`ribeiro2016why`. L'esperimento era una
messinscena, costruita per dimostrare un fatto solo: [senza una spiegazione,
nemmeno gli addetti ai lavori si accorgono facilmente che un modello funziona
per la ragione sbagliata]{.pt-matita}. Il metodo che disegna quelle macchie
colorate si chiama LIME, e lo proposero gli stessi autori insieme
all'esperimento; lo descrive la sezione sulle {doc}`spiegazioni locali
</Interpretabilita/spiegazioni-locali>`.

Il caso dei lupi ha un precedente famoso. All'inizio del Novecento, a
Berlino, un cavallo di nome Hans il Sapiente sembrava saper contare: se gli si
chiedeva «quanto fa sette più cinque?», batteva lo zoccolo dodici volte. Nel
settembre del 1904 una commissione di tredici persone lo esaminò e giunse a
due conclusioni: non c'era alcun imbroglio, e il caso meritava un'indagine
seria. L'indagine cominciò a metà ottobre, condotta dall'Istituto di
psicologia dell'università di Berlino, e a eseguire gli esperimenti fu lo
psicologo Oskar Pfungst. A fine novembre l'indagine era conclusa, e a dicembre
se ne conoscevano i risultati.

Hans non faceva aritmetica: leggeva i movimenti involontari di chi gli poneva
la domanda. L'esaminatore, chino appena in avanti per guardare lo zoccolo,
alzava impercettibilmente la testa quando i colpi arrivavano al numero giusto,
senza accorgersene, e il cavallo si fermava in quel momento. Se l'esaminatore
non conosceva la risposta, Hans sbagliava. Pfungst pubblicò un resoconto
completo degli esperimenti in un libro del 1907, che si cita ancora oggi. Da
allora si parla di **effetto Clever Hans** quando un sistema *sembra* risolvere
un problema, mentre in realtà ne risolve un altro, più facile e nascosto. Il
rilevatore di lupi è un Clever Hans fatto di silicio: dava spesso la risposta
giusta, ma per la ragione sbagliata.

Un modello, da solo, non dice *perché* decide in un certo modo. Si comporta
come una **scatola nera** (*black box*): si vedono la fotografia che entra e la
risposta che esce, e i numeri che stanno in mezzo si possono anche stampare
tutti, ma nessuno di essi dice qualcosa che una persona sappia interpretare.

Nessuno, infatti, ha scritto le regole di questo programma: il modello le ha
ricavate dagli esempi. Le regole sono i parametri del classificatore e della
rete a strati che gli sta sotto, del tipo che il {doc}`capitolo sulle reti
neurali </RetiNeurali/overview>` ha costruito un pezzo alla volta, e formano
una tabella di numeri senza nome (da milioni a centinaia di miliardi, nei
modelli di oggi).

Consideriamo la risposta che il modello dà su una fotografia: non è soltanto
«lupo», ma un punteggio, come una probabilità di 0,87 che nella fotografia ci
sia un lupo. Quel valore non è scritto in nessun punto del modello, ma è
l'effetto combinato di tutti i parametri: ciascuno spinge un poco verso il lupo
o nel senso opposto, e i loro contributi in gran parte si compensano. Stampare
il programma non serve, perché il programma *è* quella tabella, e lì dentro la
parola «neve» non compare da nessuna parte. Chiamiamo **interpretabilità**
(*interpretability*) la capacità di capire su che cosa si basa la risposta di
un modello, anche quando il modello non lo dice da sé.

Quando un modello suggerisce un film, un errore ha conseguenze modeste. Quando
invece decide se concedere un mutuo, se un tumore è maligno o se rilasciare un
imputato, la domanda «perché?» diventa una questione di fiducia e di
giustizia. In molti di questi casi gli esempi non sono fotografie, ma righe di
una tabella, una per persona, con le feature in colonna (il reddito, l'età, i
debiti in corso), e i metodi di spiegazione cercano nelle colonne le ragioni
di ciascuna risposta.

La domanda «perché?» è anche una questione di legge. Il Regolamento generale
sulla protezione dei dati dell'Unione europea (GDPR, applicabile dal 2018)
stabilisce regole per le decisioni prese da un programma senza l'intervento di
un essere umano. Chi ricorre a decisioni di questo tipo deve fornire
all'interessato, cioè alla persona a cui la decisione si riferisce,
«informazioni significative sulla logica utilizzata». Per anni i giuristi hanno
discusso se da questa norma derivi un vero e proprio «diritto alla
spiegazione». Il punto in discussione era se quelle informazioni riguardassero
il funzionamento del sistema in generale, o se l'interessato potesse pretendere
il motivo della *propria* decisione, quella e non un'altra.

Nel febbraio del 2025 la Corte di giustizia dell'Unione europea (causa
C-203/22) ha scelto la seconda lettura. Chi decide deve descrivere la
procedura e i principi che ha effettivamente applicato, in modo che
l'interessato capisca quali dei suoi dati sono stati usati e in che modo;
consegnargli l'algoritmo non basta. L'AI Act, il regolamento europeo
sull'intelligenza artificiale, aggiunge un diritto per le decisioni prese
sulla base di un sistema ad alto rischio: il diritto a spiegazioni chiare e
significative sul ruolo che il sistema ha avuto e sugli elementi principali
della decisione (art. 86) {cite}`euaiact2024`. Che cosa debba contenere, in
concreto, una spiegazione di questo tipo è ancora una questione aperta. La
differenza fra le due letture, però, corrisponde a una delle domande che
ordinano i metodi di spiegazione: spiegare il modello in generale e spiegare
una sua singola risposta sono compiti diversi, e per questo richiedono
strumenti diversi.

`````{tab} Elementare

Ti fideresti di un professore che dà sempre voti giusti e non spiega mai come
li assegna? Finché i voti sono corretti, probabilmente sì. Il giorno in cui ne
prendi uno che ti sembra ingiusto, però, senza una spiegazione non puoi capire
dove hai sbagliato, e nemmeno difenderti. Questo professore, in realtà, non
legge i compiti: guarda soltanto la calligrafia. Correggere trenta compiti a
sera gli richiederebbe tre ore, mentre la calligrafia si giudica in un
secondo; e nella sua classe, per caso, gli studenti più bravi sono anche
quelli che scrivono in modo più ordinato. La regola gli costa pochissima
fatica e funziona, e nessuno gli ha mai dato un motivo per cercarne una
migliore.

La regola funziona anche su compiti che il professore non ha mai visto: puoi
metterlo alla prova quante volte vuoi, e finché i compiti che gli porti
vengono da quella classe, i voti sono giusti. Nessuno si accorge del trucco
finché non arriva uno studente bravo con una brutta calligrafia, oppure un
somaro dalla scrittura ordinatissima. In quel caso il voto è sbagliato, e nel
registro non c'è niente che lo faccia sospettare.

Per scoprire il trucco non serve contare i voti giusti, che sono tanti:
bisogna osservare il professore mentre corregge, e vedere che i suoi occhi
vanno alla calligrafia e non al contenuto del compito. Allo stesso modo, aprire
la scatola nera vuol dire chiedere al modello non soltanto *che cosa* ha
deciso, ma anche *su che cosa* si è basato.

`````

`````{tab} Superiore

Il fenomeno degli husky prende il nome di **correlazione spuria** (*spurious
correlation*), e l'apprendimento che la sfrutta si chiama *shortcut learning*.
Una scorciatoia è una regola di decisione che funziona sui dati di prova
estratti come quelli di addestramento, e fallisce fuori da quella
distribuzione {cite}`geirhos2020shortcut`. Il modello minimizza la sua *loss*
sui dati disponibili; se una feature accessoria (la neve) è statisticamente
associata all'etichetta sia nei dati di addestramento *sia* in quelli di
prova, l'ottimizzazione la sfrutta, perché è la via più semplice per ridurre
l'errore. La metrica di
generalizzazione non rileva il fenomeno, poiché la correlazione è presente in
entrambe le partizioni, che sotto l'ipotesi di campionamento dalla stessa
distribuzione sono indistinguibili.

Ne segue l'illusione dell'accuratezza: un modello «giusto per la ragione
sbagliata» crolla non appena la distribuzione cambia (un lupo sull'erba, un
husky sulla neve), perché la scorciatoia appresa non coincide con la relazione
causale di interesse. L’interpretabilità è uno degli strumenti diagnostici che
mettono in luce la discrepanza fra ciò che il modello *dovrebbe* usare e ciò
che *usa*. L'accuratezza aggregata, per costruzione, non può rilevare questa
discrepanza; gli altri strumenti diagnostici sono le prove mirate, su dati
raccolti altrove o divisi per sottogruppi.

`````

## Perché aprire la scatola

Le ragioni per cui si chiede una spiegazione sono diverse e non hanno tutte lo
stesso peso, ma hanno una radice comune {cite}`doshi2017towards`. Un modello si
addestra facendo diminuire un solo numero, la perdita, che misura quanto le sue
risposte sono sbagliate e nient'altro. [Si chiede una spiegazione quando quel
numero non esprime tutte le richieste che facciamo al modello]{.pt-matita}. La
richiesta «riconosci l'animale» si può scrivere in una formula; per «guarda
l'animale e non lo sfondo» una formula pronta non c'è, e per «non discriminare»
le formule esistono, ma nessuna esprime tutto quello che chiediamo. Elencare le
ragioni una per una serve comunque, perché ciascuna orienta la scelta di *che
tipo* di spiegazione cerchiamo.

- **Fiducia.** Un medico non affida una diagnosi a un sistema di cui non
  capisce il ragionamento. Senza una spiegazione, però, non può nemmeno fare
  il contrario, cioè scartare il sistema con cognizione di causa.
- **Trovare i difetti.** Il caso degli husky ne è l'esempio tipico. La
  scorciatoia non è un errore di programmazione, perché il programma faceva
  esattamente quello che gli era stato chiesto. È un difetto che dai risultati
  su dati dello stesso tipo non emerge: il modello indovina spesso, e chi
  guarda soltanto quelli lo promuove. Per vederlo bisogna mettere il modello
  alla prova su dati raccolti altrove, oppure esaminare *su che cosa* si basa.
  In questo senso l'interpretabilità è, prima di tutto, uno strumento di
  ingegneria: serve a fare *debug*, cioè a cercare e togliere i difetti di un
  programma.
- **Equità.** Un modello può discriminare per genere o per provenienza anche se
  queste informazioni non gli sono state fornite: gli basta una colonna che ne
  faccia le veci, cioè un loro indicatore indiretto (in inglese *proxy*). In
  molte città il quartiere di residenza dice qualcosa sull'origine di chi ci
  abita, e un modello che rifiuta un prestito «per il quartiere» può di fatto
  rifiutarlo per la provenienza, l'informazione che non gli era stata data. Il
  modello non ha bisogno di sapere che sta discriminando: trova
  quell'indicatore nei dati e lo usa. Confrontando le risposte date a gruppi
  diversi ci si può accorgere che qualcosa non va, ma per trovarne la causa
  bisogna esaminare *su che cosa* si basa una decisione; il tema torna nel
  {doc}`capitolo sull'AI responsabile </AIResponsabile/overview>`.
- **Scoperta scientifica.** Alcuni modelli prevedono cose che nessuno sapeva
  prevedere, come il modo in cui si ripiega una proteina o la possibilità che
  una molecola nuova diventi un farmaco. In questi casi lo scopo della domanda
  si rovescia: la spiegazione non serve a controllare il modello, ma a
  imparare qualcosa dal modello. Se il modello ha colto qualcosa che noi non
  sappiamo, quel qualcosa è un'ipotesi da verificare in laboratorio, e il
  modello diventa uno strumento di osservazione, come un microscopio, oltre
  che una macchina che dà responsi.
- **Obblighi normativi.** In settori che vanno dal credito alle
  assicurazioni, un numero crescente di leggi chiede che una decisione presa
  da un programma su una persona sia, in qualche misura, spiegabile e
  contestabile.

Per tutte queste ragioni vale poi un fatto meno evidente: la stessa decisione
richiede spiegazioni diverse a seconda di chi la riceve.

`````{tab} Elementare

Tre persone diverse chiedono «perché questo prestito è stato rifiutato?», e
ciascuna si aspetta una risposta diversa. Al cliente serve sapere che cosa può
fare: «il reddito dichiarato è troppo basso rispetto alla rata; con una rata
inferiore la domanda passerebbe». All’ingegnere che ha costruito il modello
serve sapere quali colonne contano di più e se ce n'è una sospetta, cioè se in
questa tabella esiste l'equivalente della neve. All'ufficio pubblico che vigila
sulle banche, il **regolatore**, serve la garanzia che il sistema non
discrimini e che chi riceve un rifiuto possa contestarlo con qualche argomento
in mano. Una sola frase non può soddisfarli tutti e tre: una spiegazione è
«buona» o no a seconda di chi la riceve e dell'uso che ne deve fare.

Come si fa a sapere se una spiegazione ha funzionato? Il modo più affidabile è
anche il più impegnativo: dai la spiegazione a chi la userà davvero, per
esempio l'impiegata della banca allo sportello, sulle pratiche vere che ha sul
tavolo, e guardi se decide meglio di prima. Se l'impiegata non è disponibile,
scendi di un gradino: fai leggere la stessa spiegazione a persone qualunque, su
un caso inventato e più semplice, almeno per vedere se si capisce. Se non hai
nemmeno loro, resta un ripiego: misurare una proprietà della spiegazione
stessa, per esempio quanto è corta, sperando che corta voglia dire chiara.
Quest'ultimo gradino è il più debole di tutti, perché non c'è più nessuno da
convincere.

`````

`````{tab} Superiore

Doshi-Velez e Kim {cite}`doshi2017towards` sottolineano che l'interpretabilità
è relativa a un compito a valle e a un destinatario, e non è una proprietà
monolitica del modello. Da questa tesi deriva la loro tassonomia della
*valutazione* delle spiegazioni, su tre livelli di rigore decrescente:
*application-grounded* (esperti reali sul compito reale, come un medico che
usa la spiegazione in corsia), *human-grounded* (persone non esperte su
compiti semplificati, in esperimenti controllati) e *functionally-grounded*
(nessun soggetto umano, ma una definizione formale di interpretabilità usata
come proxy, per esempio la profondità di un albero). Ne segue che l'aggettivo
«spiegabile», se non si specifica *per chi* e *per fare che cosa*, è privo di
contenuto: la stessa uscita del modello va tradotta in linguaggi diversi per
lo sviluppatore, per l'utente finale e per il regolatore.

`````

Anche le scienze sociali hanno qualcosa da dire sulla forma che una
spiegazione deve avere per chi la riceve. Tim Miller
{cite}`miller2019explanation` ha passato in rassegna la letteratura di
filosofia, psicologia e scienze cognitive su come le persone chiedono e danno
spiegazioni, e ne ha ricavato quattro risultati che chi costruisce spiegazioni
automatiche tende a ignorare.

`````{tab} Elementare

Chi chiede «perché mi hanno rifiutato il prestito?» di solito intende un'altra
domanda: perché a me no, quando al mio collega, che guadagna come me, sì?
Anzitutto, quindi, una spiegazione è un confronto fra l'esito che si è
verificato e quello che ci si aspettava, e un elenco di tutte le colonne con il
loro peso non risponde a nessun confronto. Una spiegazione è poi una scelta:
delle mille cause di una decisione le persone ne vogliono una o due, e le
scelgono in modo prevedibile, per esempio mettendo le cause insolite prima di
quelle ordinarie.

Anche le probabilità contano, ma convincono meno di una causa: la frase
«nove clienti su dieci come te non restituiscono il prestito» spiega meno
della frase «la rata supera metà del tuo reddito». Infine, una spiegazione fa
parte di una conversazione: si adatta alle conoscenze di chi ascolta, e se non
basta, chi ascolta fa un'altra domanda.

Queste qualità descrivono ciò che le persone trovano soddisfacente, e non ciò
che è vero del modello: una spiegazione può averle tutte e quattro ed essere
falsa.

`````

`````{tab} Superiore

Miller {cite}`miller2019explanation` riassume la letteratura in quattro
risultati. Anzitutto le spiegazioni sono *contrastive*, nel senso della
filosofia della spiegazione e non dell'apprendimento contrastivo: la domanda
non è «perché $P$?», ma «perché $P$ invece di $Q$?», dove $Q$, detto *foil*
nella terminologia di Lipton, è spesso implicito. La risposta cita una
differenza causale fra la storia di $P$ e quella di non-$Q$. Le spiegazioni
sono poi *selezionate*: le persone scelgono una o due cause fra molte, con
distorsioni documentate (per esempio a favore delle cause anomale). Le
probabilità contano, ma il riferimento a probabilità o a regolarità
statistiche spiega meno del riferimento a cause, e una generalizzazione
statistica che nessun meccanismo causale sostiene soddisfa poco. Le
spiegazioni, infine, sono *sociali*: sono un trasferimento di conoscenza
all'interno di una conversazione, calibrato sulle conoscenze che chi spiega
attribuisce all'interlocutore.

Da questi risultati discendono alcuni requisiti per i metodi: rispondere a
domande contrastive, come fanno le spiegazioni controfattuali delle
{doc}`spiegazioni locali </Interpretabilita/spiegazioni-locali>`, scegliere
poche cause invece di distribuire il merito su tutte, e permettere domande
successive. Il limite dell'argomento è che descrive ciò che soddisfa chi
riceve la spiegazione, e non ciò che è fedele al modello: le due proprietà
sono indipendenti, come mostra la sezione «Una spiegazione può convincere ed
essere falsa».

`````

## Una mappa delle spiegazioni

I metodi per spiegare un modello sono decine, e presi tutti insieme sembrano
un elenco disordinato. Tre domande li mettono in ordine, e sono quasi
indipendenti l'una dall'altra: l'unico legame fra loro è che la lettura di un
modello che si spiega da sé vale, per costruzione, soltanto per quel tipo di
modello.

`````{tab} Elementare

A ciascun metodo di spiegazione si possono fare tre domande.

- Il modello si legge da sé, o va spiegato dopo? Alcuni modelli decidono con
  una catena di domande a cui si risponde sì o no («il reddito supera i
  30 000? se no, rifiuta; se sì, l'età supera i 40?»). Disegnato, un modello
  di questo tipo si biforca a ogni domanda, come l'albero di decisione già
  incontrato: leggerlo è come seguire una ricetta, e per questo lo diciamo
  trasparente. Un modello con milioni di numeri al suo interno, invece, non si
  legge così: serve uno strumento esterno che lo interroghi *dopo* che ha
  finito di imparare, e una spiegazione ottenuta in questo modo si chiama
  **post-hoc**, dal latino «dopo questo».
- Vuoi capire tutto il modello, o una singola decisione? La frase «In
  generale questo modello dà molto peso al reddito» riguarda il modello nel
  suo insieme, ed è una spiegazione *globale*. La frase «*Questo* prestito è
  stato rifiutato per via della rata troppo alta» riguarda una risposta sola,
  ed è una spiegazione *locale*. Può succedere di non riuscire a capire il
  modello intero e di riuscire benissimo, invece, a spiegare la pratica di un
  singolo cliente.
- Lo strumento funziona solo per un tipo di modello, o per qualunque modello?
  Alcuni metodi hanno bisogno di sapere com'è fatto il modello al suo interno,
  e valgono solo per quel tipo di modello. Altri non lo aprono nemmeno: gli
  passano un caso, ne ricevono la risposta e ricominciano con un altro caso,
  cento o mille volte, finché dalle risposte non emerge una regola. Questi
  ultimi funzionano con qualunque modello e si chiamano *agnostici*: la parola,
  presa in prestito dalla filosofia, qui significa soltanto «che non si
  pronuncia su com'è fatto il modello». Per questo i metodi agnostici devono
  fare molti tentativi: gli altri leggono direttamente l'interno del modello,
  mentre questi ne ricostruiscono il comportamento a forza di domande.

Con le risposte alle tre domande ogni metodo trova il suo posto.

`````

`````{tab} Superiore

Seguendo l'organizzazione di Molnar {cite}`molnar2022interpretable`,
classifichiamo i metodi lungo tre assi.

- **Intrinseca vs post-hoc.** L'interpretabilità *intrinseca* è una proprietà
  strutturale del modello, vincolato a priori a essere leggibile, come la
  regressione lineare o logistica, gli alberi poco profondi e i sistemi a
  regole. L'interpretabilità *post-hoc* si applica dopo l'addestramento a un
  modello già dato, senza alterarne l'architettura, per esempio calcolando
  l'importanza delle feature o costruendo surrogati locali.
- **Globale vs locale.** Una spiegazione *globale* descrive il comportamento
  del modello sull'intero dominio: quali feature contano in media e che forma
  ha la dipendenza. Una spiegazione *locale* riguarda una singola predizione
  $f(\mathbf{x}_0)$, e risponde alla domanda: perché *questo* input ha
  prodotto *questa* uscita? I due livelli richiedono metodi diversi, e un
  modello con una superficie decisionale complessa può essere globalmente
  incomprensibile ma localmente approssimabile.
- **Model-specific vs model-agnostic.** Un metodo *specifico* sfrutta la
  struttura interna di una classe di modelli, come i coefficienti di un GLM o
  i gradienti di una rete. Un metodo *agnostico* accede solo alla funzione
  input→output $f$ e resta valido per qualunque modello, ma deve stimarne il
  comportamento per campionamento, invece di leggerlo dai parametri.

I tre assi sono in gran parte indipendenti; fa eccezione l'interpretabilità
intrinseca, che per definizione è sempre specifica del modello
{cite}`molnar2022interpretable`. Per mostrare l'indipendenza serve un esempio
che separi gli assi, e i due esempi più immediati non lo fanno. LIME, uno dei
metodi di spiegazione locale, è post-hoc, locale e agnostico; i coefficienti di
una regressione lineare sono intrinseci, globali e specifici. I due stanno
quindi agli estremi opposti di tutti e tre gli assi.

Un esempio che separa gli assi è l'importanza per rimescolamento
(*permutation importance*) della {doc}`sezione su alberi e metodi ensemble
</MachineLearning/alberi-ensemble>`, che rimescola a caso una colonna e misura
di quanto il modello peggiora. Come LIME è post-hoc e agnostica, ma è globale,
perché il suo risultato vale per tutti gli esempi insieme e non per una
risposta sola.

`````

```{figure} ../figures/interpretabilita-tre-assi.svg
:name: fig-interpretabilita-assi
:alt: "Tre assi orizzontali sovrapposti, ognuno con un capo a sinistra e uno a destra: si legge da sé (trasparente) contro si spiega dopo (post-hoc); tutto il modello (globale) contro una risposta sola (locale); un tipo di modello (specifico) contro qualunque modello (agnostico). Su ogni asse sono appoggiati tre metodi, ciascuno con il suo colore e una spezzata che unisce le sue tre scelte. I coefficienti di una regressione lineare stanno a sinistra su tutti e tre gli assi e la loro spezzata è diritta; LIME, il metodo che spiega una risposta per volta, sta a destra su tutti e tre e anche la sua è diritta; rimescolare una colonna per vedere quanto peggiora il modello sta a destra sul primo asse, a sinistra sul secondo e a destra sul terzo, e la sua spezzata zigzaga."
:width: 100%

Le tre domande, con tre metodi collocati sugli assi: ogni metodo ha il suo
colore, e una linea spezzata unisce le sue tre risposte. L'indipendenza delle
tre scelte si vede dalla sola linea che cambia lato, quella dell'importanza per
rimescolamento. Questo metodo rimescola a caso i valori di una colonna e
misura quanto il modello peggiora: si calcola a modello già addestrato e vale
per qualunque modello, ma il risultato riguarda il modello intero e non una
risposta sola.
```

Le tre domande, e con loro la {numref}`fig-interpretabilita-assi`, dicono
*come* lavora un metodo, ma non che cosa restituisce. Su questo punto è facile
sbagliare, perché la parola «spiegazione» indica oggetti di forma molto
diversa:

- una classifica delle colonne, valida per tutti gli esempi insieme, come «in
  questo modello il reddito conta più dell'età, e il colore preferito non conta
  niente» (è l'importanza delle feature);
- la scomposizione di un singolo caso, che non dice in che ordine stanno le
  colonne, ma quanto ciascuna ha spostato *questa* risposta rispetto a una
  risposta di riferimento, per esempio quella che il modello dà in media. In
  alcuni metodi la somma delle quote è esattamente uguale alla distanza fra le
  due risposte, senza residui (è il caso dei valori di Shapley); in altri la
  somma non coincide con la distanza;
- una regola scritta, come «finché il reddito supera 30 000 e non ci sono
  ritardi di pagamento, la risposta è quasi sempre sì» (un *anchor*);
- un altro caso, quasi identico al primo, in cui la risposta cambia, come «con
  6 000 euro di reddito in più sarebbe stato un sì» (un controfattuale);
- una macchia colorata sovrapposta a una fotografia, come quelle che hanno
  rivelato il ruolo della neve (una mappa di salienza, o di attribuzione);
- un componente del modello indicato direttamente, come la soglia su cui un
  albero si biforca o il piccolo gruppo di neuroni che insieme svolgono un
  compito riconoscibile. È la sola delle sei forme che consiste in un pezzo
  *del* modello, invece che in una descrizione delle sue risposte, e per questo
  vale soltanto per il tipo di modello che si sta esaminando, mai per un
  modello qualsiasi {cite}`molnar2022interpretable`. Questa forma è propria dei
  modelli trasparenti e, all'interno delle reti, dell'interpretabilità
  meccanicistica descritta nella {doc}`sezione su attribuzione e
  meccanicistica </Interpretabilita/attribuzione-e-meccanicistica>`.

Queste sei forme sono molto diverse fra loro. Soltanto la prima e la seconda
sembrano simili, ma la somiglianza è apparente: una classifica non dice niente
sul tuo caso, e la scomposizione del tuo caso non è una classifica valida per
tutti. Davanti alla parola «spiegazione», quindi, la prima domanda da porsi è
a quale delle sei forme si riferisce.

C'è poi una quarta domanda, che non riguarda il funzionamento di un metodo ma
stabilisce quale risposta sia quella giusta: si vuole spiegare il modello, o
il mondo? Sembrano la stessa cosa, e un esempio mostra che non lo sono.

Supponiamo che nella tabella ci siano due colonne che contengono quasi la
stessa informazione, due colonne gemelle: lo stipendio del mese e il reddito
dichiarato in un anno. Chi ha alto l'uno ha alto anche l'altro, quindi al
modello ne basta una: in questo esempio il modello ha scelto lo stipendio e ha
ignorato il reddito annuo. Se ora ci chiediamo quanto vale ciascuna delle due
colonne, ci accorgiamo che la domanda si può intendere in due modi diversi.

- «Su che cosa si appoggia questo programma?» La risposta è: tutto sullo
  stipendio, zero sul reddito annuo. È la verità sul programma, perché se
  cancelli la colonna del reddito annuo non cambia niente.
- «Che cosa ci dice il dato?» La risposta è: metà e metà. Le due colonne
  contengono la stessa informazione, il modello ne ha scelta una per caso, e se
  lo si addestrasse di nuovo su altri esempi potrebbe scegliere l'altra. Non
  c'è alcuna ragione per attribuire più merito a una colonna che all'altra, e
  quindi il merito si divide in parti uguali.

Nessuna delle due risposte è sbagliata, perché rispondono a domande diverse, e
[chi usa un metodo senza sapere a quale delle due domande risponde legge nel
numero più di quanto il numero contenga]{.pt-matita}. Chi cerca un difetto nel
modello vuole la prima risposta. Chi cerca una causa nel mondo vorrebbe la
seconda, ma nemmeno quella gli darà ciò che cerca. Un modello ha visto soltanto
cose che si presentano insieme (si dice che sono **correlate**) e non ha mai
fatto un esperimento; e due cose che si presentano insieme non sono
necessariamente l'una la causa dell'altra. Questa alternativa si ripresenterà
più volte, ogni volta che due metodi, entrambi ragionevoli, daranno due numeri
diversi per lo stesso caso.

## Un modello che si spiega da sé

La prima delle tre domande separa i modelli che si leggono da sé da quelli che
vanno spiegati dopo. Un modello del primo tipo si chiama **trasparente** o,
con il termine della letteratura, interpretabile in modo intrinseco.

L'esempio più chiaro è l'albero di decisione già incontrato, tenuto basso,
con poche domande, e costruito con qualche riga di codice.

I dati sono quelli di un dataset classico, l’`iris`: 150 fiori di iris di tre
specie diverse, ciascuno descritto da quattro misure in centimetri (lunghezza
e larghezza del petalo, e le stesse due misure del sepalo, l'elemento più
esterno del fiore, che negli iris è più lungo del petalo). Il compito è
riconoscere la specie a partire dalle quattro misure.

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, export_text

# Un modello intrinsecamente interpretabile: un albero volutamente basso
iris = load_iris()
X, y = iris.data, iris.target
albero = DecisionTreeClassifier(max_depth=2, random_state=0)
albero.fit(X, y)

# Tutta la "logica" del modello è leggibile come una ricetta di if-then
print(export_text(albero, feature_names=list(iris.feature_names)))
```

```text
|--- petal width (cm) <= 0.80
|   |--- class: 0
|--- petal width (cm) >  0.80
|   |--- petal width (cm) <= 1.75
|   |   |--- class: 1
|   |--- petal width (cm) >  1.75
|   |   |--- class: 2
```

Le tre righe che contengono `class` indicano le tre specie, numerate da zero
come si usa in programmazione. Le altre quattro righe sono due domande, una
dentro l'altra, ciascuna con le sue due risposte, e danno tre regole, tutte su
una sola misura, la larghezza del petalo: fino a 0,80 cm il fiore appartiene
alla prima specie, fra 0,80 e 1,75 alla seconda, oltre 1,75 alla terza. Non
serve nessuno strumento esterno, né una spiegazione aggiunta dopo: il modello
*è* la propria spiegazione, e occupa sette righe.

Confrontiamo ora l'albero con un modello più complesso. Al posto di un solo
albero se ne possono far crescere centinaia, tutti un po’ diversi fra loro, e
far votare le loro risposte: è la foresta casuale, il metodo descritto nella
{doc}`sezione su alberi e metodi ensemble </MachineLearning/alberi-ensemble>`.
Per misurare quale modello indovina di più si usa la validazione incrociata:
si dividono i 150 fiori in dieci gruppi, si addestra il modello su nove gruppi
e lo si interroga sul decimo. Si ripete dieci volte, cambiando ogni volta il
gruppo tenuto da parte, così che ogni fiore prima o poi faccia parte
dell'esame.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

# dieci gruppi: nove per imparare, uno per l'esame, e si gira dieci volte
albero_alto = DecisionTreeClassifier(max_depth=3, random_state=0)
foresta = RandomForestClassifier(n_estimators=300, random_state=0)
for nome, m in [("alberello", albero), ("alberello più alto", albero_alto),
                ("foresta casuale", foresta)]:
    giusti = cross_val_score(m, X, y, cv=10).mean()
    print(f"{nome:18} {giusti:.1%}, "
          f"cioè {round(giusti * len(y))} fiori su {len(y)}")
```

```text
alberello          94.7%, cioè 142 fiori su 150
alberello più alto 96.0%, cioè 144 fiori su 150
foresta casuale    96.0%, cioè 144 fiori su 150
```

Una foresta mette ai voti molti alberi cresciuti su campioni diversi, e il voto
sbaglia meno del singolo albero quando gli errori dei singoli alberi non vanno
tutti nella stessa direzione. In questo caso la foresta indovina il 96,0% dei
fiori contro il 94,7% dell'alberello, ma su 150 fiori la differenza è di due
fiori, troppo pochi per concludere che la foresta sia più brava. La logica
della foresta, però, non si può più stampare, perché a decidere sono centinaia
di alberi che votano, e non uno solo. Addestrare un modello che non si legge, e
affidarsi poi ai metodi di spiegazione, conviene quando esiste davvero uno
scambio fra leggibilità e accuratezza, cioè quando il modello che non si legge
indovina parecchio di più di un modello leggibile.

I due fiori di differenza, poi, dipendono dal limite di profondità che
abbiamo imposto noi all'albero per farlo stare in sette righe, e non misurano
quanto si perde scegliendo un modello leggibile. Con una domanda in più, cioè
con profondità tre, l'albero si stampa ancora tutto in una schermata e
indovina 144 fiori, tanti quanti ne indovina la foresta. Su questi
fiori, quindi, lo scambio non c'è.

## Una spiegazione può convincere ed essere falsa

Nelle spiegazioni c'è una trappola in cui anche i ricercatori sono caduti
più di una volta. Una spiegazione ricavata dopo, a decisione presa, descrive
dall'esterno il calcolo che il modello ha eseguito, e una descrizione può
essere convincente e sbagliata nello stesso tempo.

`````{tab} Elementare

Un telecronista spiega perché un calciatore ha tirato in quel modo: «ha visto
il portiere spostarsi». La spiegazione sembra sensata, perché il telecronista
sta guardando la stessa partita che guardi tu, ma lui non è nella testa del
calciatore, che magari è soltanto scivolato. La spiegazione è *credibile* e
*falsa* nello stesso tempo, e il telecronista non sta mentendo: cerca di
indovinare dall'esterno, perché non può fare altro.

Anche quando indovina, indovina soltanto su quel tiro. Per raccontarlo, il
telecronista si è costruito in testa un calciatore semplificato, che in quei
tre secondi si muove come quello vero; sul rigore all'ottantesimo, però, lo
stesso calciatore immaginario si muove in modo diverso da quello vero, e la
spiegazione che il telecronista ne ricava è sbagliata. Aver spiegato bene
un'azione, quindi, non vuol dire aver capito il giocatore.

Uno strumento che spiega un modello dall'esterno si trova nella stessa
posizione del telecronista, sia che costruisca una copia semplificata del
modello, sia che si limiti a interrogarlo caso per caso. Può produrre una
motivazione che a noi sembra ragionevole e che non corrisponde al modo in cui
il modello ha deciso. Chiamiamo **fedeltà** quanto la spiegazione aderisce al
funzionamento del modello, e **plausibilità** quanto la spiegazione ci
convince. Sono due proprietà diverse, e la seconda è pericolosa quando manca
la prima: una spiegazione convincente ma infedele ci porta a fidarci di un
modello che non lo merita.

A occhio, però, le due proprietà non si distinguono: una spiegazione che
convince e una spiegazione vera si presentano allo stesso modo. Per smascherare
una spiegazione infedele bisogna provare a farla fallire: si cambia qualcosa
nel modello e si osserva se la spiegazione cambia di conseguenza. Se non
cambia, la spiegazione non descriveva il modello. Su questa idea si basa un
esperimento, descritto nella {doc}`sezione sull'attribuzione e
sull'interpretabilità
meccanicistica </Interpretabilita/attribuzione-e-meccanicistica>`, che boccia
parecchi metodi in uso.

`````

`````{tab} Superiore

Un'importante famiglia di spiegazioni post-hoc costruisce un modello
surrogato $g$, interpretabile, che approssima la scatola nera $f$ in un
intorno del punto di interesse. La qualità del surrogato si misura con la
**fedeltà locale** (*local fidelity*), cioè con il grado di accordo fra $g$ e
$f$ sui punti $\mathbf{z}$ vicini a $\mathbf{x}_0$. La si quantifica
attraverso il suo opposto, misurando quanto i due modelli *discordano*:

$$
\text{infedeltà}(g; \mathbf{x}_0) = \mathbb{E}_{\mathbf{z}}
\big[\, \pi_{\mathbf{x}_0}(\mathbf{z})\,
\ell\!\left(g(\mathbf{z}),\, f(\mathbf{z})\right) \,\big],
$$

dove $\pi_{\mathbf{x}_0}$ è un peso di prossimità, grande sui punti
$\mathbf{z}$ vicini a $\mathbf{x}_0$ e quasi nullo su quelli lontani. I punti
$\mathbf{z}$ sono perturbazioni estratte da una distribuzione di campionamento
scelta da chi usa il metodo (in LIME, sui dati in tabella, ogni colonna si
estrae per conto suo dalla propria distribuzione nei dati di addestramento, per
cui la località è affidata soltanto a $\pi_{\mathbf{x}_0}$). Infine $\ell$ è
una loss adatta al tipo di uscita: l'indicatrice di disaccordo per etichette
discrete, uno scarto quadratico per probabilità o punteggi continui. La
quantità cresce al diminuire della fedeltà di $g$ a $f$ in quell'intorno, e
all'estremo vale zero se il surrogato riproduce esattamente la scatola nera sui
punti campionati.

La **plausibilità** misura invece quanto la spiegazione appare sensata a un
essere umano. Una fedeltà alta *sull'intorno* non garantisce nulla
*globalmente*, e non implica la plausibilità né ne è implicata. Nulla vieta a
un surrogato di essere plausibile e infedele, oppure fedele e controintuitivo.
È il difetto costitutivo dei metodi a surrogato: approssimano, e
un'approssimazione può ingannare. Non tutti i metodi post-hoc funzionano così
(l'importanza per rimescolamento, i controfattuali e le attribuzioni
interrogano $f$ direttamente, senza copie intermedie), ma la distinzione fra
plausibilità e fedeltà vale per ogni spiegazione, comunque sia prodotta.

`````

Su come affrontare questo rischio la letteratura è divisa. Per capire il
dibattito bisogna partire dalla convinzione che vi si mette in discussione:
l'idea che chiarezza e bravura siano in conflitto, cioè che un
modello leggibile sia necessariamente meno bravo di uno oscuro, e che quindi
convenga accettare l'oscurità per avere ragione più spesso. La bravura, qui,
si misura con l'accuratezza, cioè con la quota di risposte giuste. Chiamiamo
quella convinzione il presunto **scambio fra accuratezza e chiarezza**
(*accuracy-interpretability trade-off*): sui fiori dell'iris questo scambio
non c'era.

Cynthia Rudin {cite}`rudin2019stop` sostiene una tesi netta: per le decisioni
ad alta posta in gioco, come quelle della giustizia, della sanità e del
credito, si dovrebbe smettere di spiegare le scatole nere e usare direttamente
modelli leggibili. L'argomento è duplice. Primo: una spiegazione infedele è
peggio di nessuna spiegazione, perché dà una falsa sensazione di controllo.
Secondo, e più radicale: su molti problemi reali quello scambio semplicemente
non esiste. Quando i dati stanno in una tabella e ogni colonna ha un
significato preciso (il reddito, l'età, la pressione arteriosa), un modello
trasparente ben costruito raggiunge spesso la stessa accuratezza della scatola
nera, e allora l'oscurità non porta alcun vantaggio.

Non tutti concordano, perché non tutti i dati stanno in una tabella. Su
fotografie, testi e suoni le colonne di partenza sono i pixel o le lettere, che
presi uno per uno non significano nulla, e su questi dati le reti profonde
restano di gran lunga i modelli più accurati. Le strade allora sono due:
spiegare la rete dopo l'addestramento, con i metodi dell'attribuzione e
dell'interpretabilità meccanicistica, oppure costruirla leggibile fin dal
progetto. Rudin stessa porta l'esempio delle reti che terminano con uno strato
di prototipi. Queste reti decidono confrontando parti dell'immagine da
classificare con parti di immagini viste durante l'addestramento (la testa di
questo uccello somiglia alla testa tipica di quella specie), e in questo modo
la spiegazione coincide con il calcolo {cite}`rudin2019stop`. È una strada più
recente, e la spiegazione post-hoc resta la più seguita.

Le due posizioni concordano però su un punto, formulato nel 2017 da due
ricercatrici, Finale Doshi-Velez e Been Kim {cite}`doshi2017towards`: [una
spiegazione va misurata, non esibita]{.pt-matita}. Chi produce una
spiegazione deve dichiarare che cosa ha misurato e con quale esperimento, come
si fa per l’accuratezza di un modello, che nessuno dichiarerebbe senza dire su
quali casi l'ha calcolata.

Resta da spiegare perché, sui dati in tabella, lo scambio fra accuratezza e
chiarezza manchi così spesso. La ragione ha un nome preso dal cinema,
**effetto Rashomon**, e Leo Breiman ne fece una delle lezioni di un saggio del
2001 {cite}`breiman2001statistical`.

`````{tab} Elementare

Nel film *Rashomon* di Akira Kurosawa quattro testimoni raccontano lo stesso
delitto, e ognuno ne dà una versione diversa dalle altre. Con i dati succede
qualcosa di simile: modelli diversi prevedono gli stessi esempi quasi con la
stessa bravura (per esempio il 79,7% di risposte giuste l'uno e il 79,65%
l'altro), ma raccontano storie diverse su che cosa conta. Se il reddito
dell'anno e lo stipendio del mese vanno quasi sempre insieme, un modello può
basarsi sul reddito e un altro sullo stipendio, e i due sbagliano quasi lo
stesso numero di volte. Se chiedi a ciascuno quale colonna conta, ottieni due
risposte opposte, ciascuna vera per il modello che la dà.

Ne derivano due conseguenze. La prima è un'avvertenza: la spiegazione di un
modello dice come ragiona quel modello, non come sono fatti i dati. Per sapere
quanto conta una colonna bisogna guardare tutto il gruppo dei modelli quasi
migliori, e allora la risposta è un intervallo: per il reddito, da niente a
molto. La seconda conseguenza è l'argomento di Cynthia Rudin: se i modelli
quasi migliori sono tanti, è probabile che fra loro ce ne sia uno semplice da
leggere, e conviene cercare quello invece di spiegare il più complicato. È
probabile, però, non garantito: quando i modelli buoni sono pochi, quello
semplice può mancare.

`````

`````{tab} Superiore

Breiman chiama effetto Rashomon la molteplicità dei modelli buoni. Nel suo
esempio, fra i circa $140\,000$ sottoinsiemi di cinque variabili su trenta di
una regressione lineare, ce ne sono di solito parecchi con la somma dei
quadrati dei residui entro l'uno per cento della minima, e ciascuno racconta
una storia diversa su quali variabili contano {cite}`breiman2001statistical`.
In forma generale, dati uno spazio di ipotesi $\mathcal{F}$, una perdita
empirica $\hat{\mathcal{L}}$ e il suo minimizzatore $\hat{f}$, il *Rashomon
set* con soglia $\theta$ è

$$
\hat{R}(\mathcal{F}, \theta) = \{ f \in \mathcal{F} : \hat{\mathcal{L}}(f) \le \hat{\mathcal{L}}(\hat{f}) + \theta \}.
$$

La definizione, in questa forma, è di Semenova, Rudin e Parr
{cite}`semenova2022existence`, che del set misurano anche la dimensione con il
*Rashomon ratio*, la frazione dello spazio (in volume, sotto un prior
uniforme) che cade nel set. Gli autori sostengono che, quando il rapporto è
grande, è probabile che il set contenga modelli quasi ottimi di una classe più
semplice: è la ragione tecnica della tesi di Rudin {cite}`rudin2019stop`, e
resta un argomento probabilistico, non una garanzia.

L'altra faccia del fenomeno riguarda l'importanza delle variabili. Fisher,
Rudin e Dominici {cite}`fisher2019models` definiscono la *model class reliance*
come l'intervallo fra il minimo e il massimo della *model reliance* di una
variabile sui modelli del Rashomon set (che essi definiscono rispetto a un
modello di riferimento), e mostrano come stimarlo. L'importanza calcolata su un
solo modello è un punto di quell'intervallo, e con variabili correlate
l'intervallo può andare da un'importanza nulla a valori elevati. Il rapporto e
l'intervallo dipendono entrambi dalla classe $\mathcal{F}$ e dalla soglia
scelte.

`````

Per osservare l'effetto Rashomon costruiamo dati in cui la risposta dipende dal
reddito e dall'età, con uno stipendio mensile che è quasi una copia del reddito
annuo. Su questi dati confrontiamo tre modelli: due regressioni logistiche (il
modello che somma punti per ogni colonna e ne ricava una probabilità), una sul
reddito e sull'età e una sullo stipendio e sull'età, e un boosting (una somma
di molti alberi piccoli) su tutte e tre le colonne. Per ciascun modello il
programma stampa l'accuratezza su dati nuovi e l'importanza del reddito e dello
stipendio, misurata come calo di accuratezza quando si rimescola la colonna, in
media su venti rimescolamenti.

Infine il programma regola il boosting: fra sei combinazioni di profondità
degli alberi e passo di apprendimento sceglie quella che dà il risultato
migliore con la validazione incrociata sui soli dati di addestramento. Poi
conta su quanti casi di prova il boosting regolato e la prima regressione
logistica non sono d'accordo.

```python
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)
n = 4000
reddito = rng.normal(size=n)
stipendio = reddito + 0.1 * rng.normal(size=n)  # quasi una copia del reddito
eta = rng.normal(size=n)
y = (reddito + eta + rng.normal(size=n) > 0).astype(int)
X = np.column_stack([reddito, stipendio, eta])
X_tr, X_te, y_tr, y_te = X[:2000], X[2000:], y[:2000], y[2000:]
nomi = ["reddito", "stipendio", "età"]

def importanza(modello, colonne, j, ripetizioni=20):
    """Quanto cala l'accuratezza rimescolando la colonna j, in media su più rimescolamenti
    (zero se il modello non la usa)."""
    if j not in colonne:
        return 0.0
    base, cali = modello.score(X_te[:, colonne], y_te), []
    for r in range(ripetizioni):
        A = X_te.copy()
        A[:, j] = np.random.default_rng(r).permutation(A[:, j])
        cali.append(base - modello.score(A[:, colonne], y_te))
    return float(np.mean(cali))

modelli = {"logistica su reddito ed età": (LogisticRegression(), [0, 2]),
           "logistica su stipendio ed età": (LogisticRegression(), [1, 2]),
           "boosting su tutte e tre": (GradientBoostingClassifier(random_state=0), [0, 1, 2])}
for nome, (m, colonne) in modelli.items():
    m.fit(X_tr[:, colonne], y_tr)
    imp = ", ".join(f"{nomi[j]} {importanza(m, colonne, j):.3f}" for j in (0, 1))
    print(f"{nome:30}: accuratezza {m.score(X_te[:, colonne], y_te):.4f}; "
          f"importanza {imp}")

# il boosting regolato: profondità e passo scelti con la validazione incrociata
# sui soli dati di addestramento, perché i dati di prova servono a giudicare
griglia = [(d, lr) for d in (1, 2, 3) for lr in (0.03, 0.1)]
def boosting(d, lr):
    return GradientBoostingClassifier(max_depth=d, learning_rate=lr,
                                      random_state=0)
voti = [cross_val_score(boosting(d, lr), X_tr, y_tr, cv=5).mean()
        for d, lr in griglia]
d, lr = griglia[int(np.argmax(voti))]
regolato = boosting(d, lr).fit(X_tr, y_tr)
print(f"boosting regolato (profondità {d}, passo {lr}): "
      f"accuratezza {regolato.score(X_te, y_te):.4f}")

# quanto è netta la differenza: i casi di prova su cui i due non sono d'accordo
logistica = modelli["logistica su reddito ed età"][0]
giusta_l = logistica.predict(X_te[:, [0, 2]]) == y_te
giusta_b = regolato.predict(X_te) == y_te
print(f"casi indovinati solo dalla logistica: {np.sum(giusta_l & ~giusta_b)}, "
      f"solo dal boosting regolato: {np.sum(~giusta_l & giusta_b)}")
```

```text
logistica su reddito ed età   : accuratezza 0.7970; importanza reddito 0.158, stipendio 0.000
logistica su stipendio ed età : accuratezza 0.7965; importanza reddito 0.000, stipendio 0.157
boosting su tutte e tre       : accuratezza 0.7825; importanza reddito 0.126, stipendio 0.004
boosting regolato (profondità 2, passo 0.03): accuratezza 0.7855
casi indovinati solo dalla logistica: 65, solo dal boosting regolato: 42
```

Le due regressioni logistiche sono ugualmente buone ($0{,}7970$ e $0{,}7965$),
ma raccontano storie opposte: per la prima conta il reddito e lo stipendio non
conta niente, per la seconda vale il contrario, e quasi la stessa importanza
passa da una colonna all'altra ($0{,}158$ e $0{,}157$). Chi guardasse una sola
regressione concluderebbe che una delle due colonne è inutile; fra questi tre
modelli, tutti buoni, invece, l'importanza del reddito va da zero a $0{,}158$.

Il modello più complicato non fa meglio dei due semplici: ottiene $0{,}7825$
così com'è e $0{,}7855$ regolato, contro $0{,}7970$ e $0{,}7965$. Per capire
quanto sia netta la differenza bisogna guardare i casi in cui i modelli non
sono d'accordo, perché su tutti gli altri sbagliano o indovinano insieme: su
2000 casi di prova, solo la regressione logistica ne indovina 65 e solo il
boosting ne indovina 42. Questi numeri bastano per dire che il boosting non fa
meglio; per dire di quanto faccia peggio, invece, poco più di cento disaccordi
sono troppo pochi. Su dati come questi, quindi, in cui la risposta dipende
davvero da una somma pesata, lo scambio fra accuratezza e chiarezza non c'è.

## Dai modelli trasparenti ai circuiti

In questo capitolo il percorso ha tre tappe: prima i modelli trasparenti e le
misure che valgono per un modello qualsiasi, preso nel suo insieme; poi le
spiegazioni di una risposta sola; infine le reti profonde, osservate prima
dall'esterno, pixel per pixel, e poi dall'interno.

La prima tappa riprende i modelli trasparenti: l'albero sugli iris e i
modelli che rispondono con una somma, tanti punti per il reddito e tanti per
l'età. Li abbiamo già incontrati nel {doc}`capitolo sul Machine Learning
</MachineLearning/overview>`, e qui li rileggiamo con un'altra domanda in
mente: quanto sono leggibili? Seguono i modi di misurare su che cosa si basa
in media un modello qualsiasi, considerando tutti gli esempi insieme: la
classifica delle colonne, che si chiama importanza delle feature, e le curve
che mostrano non solo quanto agisce una colonna, ma anche *come* agisce. La
tappa si chiude con un modo di spiegare un'intera raccolta di dati attraverso
pochi esempi scelti con cura, i prototipi, accompagnati dai casi che quegli
esempi rappresentano male.

La seconda tappa, quella delle spiegazioni locali, riguarda una risposta sola.
Il primo metodo costruisce, attorno al caso da spiegare e soltanto lì, un
modello semplice che imita quello vero, detto surrogato locale. Il metodo si
chiama LIME, ed è quello che ha disegnato le macchie sulla neve. Il secondo
metodo ripartisce fra le colonne il merito di una risposta, con una regola che
viene da un problema del 1953: come dividere in modo equo il guadagno di
un'impresa fra i soci che vi hanno lavorato. Quelle quote sono i valori di
Shapley, e il metodo che le calcola, o le stima, in tempi ragionevoli si chiama
SHAP. Il terzo metodo risponde alla domanda più pratica di tutte, «che cosa
avrebbe dovuto essere diverso perché la risposta cambiasse?», e produce le
spiegazioni controfattuali.

La stessa domanda locale ammette poi altre due risposte: una regola che dice
quali condizioni bastano perché la risposta resti quasi sempre la stessa, e
l'elemento che manca e che, se fosse presente, la cambierebbe.

La terza tappa entra nelle reti profonde. Qui la domanda diventa quanto ogni
parte dell'ingresso, ogni singolo pixel, ha contribuito a una risposta: quella
quota di merito si chiama attribuzione, e l'immagine che la disegna sopra la
fotografia si chiama mappa di salienza. I metodi che producono queste mappe
appartengono a tre famiglie (alcuni misurano una pendenza, altri dividono il
risultato all'indietro, altri ancora tolgono una parte dell'ingresso e
osservano che cosa cambia), e non tutti superano le prove con cui si controlla
se una mappa descrive davvero il modello. La stessa domanda vale per i pesi di
attenzione della {doc}`sezione sul meccanismo di
attenzione </Transformers/attenzione>`: sembrano una spiegazione già pronta, ma
sono un indizio.

Si guarda poi dentro la rete: a che cosa risponde ciascun filtro e quale
informazione è codificata in ciascuno strato. Infine viene il tentativo più
ambizioso e più recente, quello di smontare una rete un componente alla volta,
come un ingegnere apre un chip per capire che cosa fa ciascuna parte. Questo
tentativo si chiama interpretabilità meccanicistica, e i componenti che cerca
di isolare, piccoli gruppi di neuroni che insieme svolgono un compito
riconoscibile, si chiamano circuiti.

L’interpretabilità è legata all’AI responsabile. Aprire la scatola nera è il
primo passo per costruire sistemi di cui ci si possa fidare, e che si possano
contestare quando sbagliano. Il rilevatore di lupi era stato truccato di
proposito, per dimostrare quanto sia facile non accorgersi della scorciatoia.
I modelli addestrati su dati reali, invece, imparano scorciatoie dello stesso
tipo senza che nessuno le costruisca, e un'accuratezza alta sui dati di prova
non le rivela: le scoprono le prove mirate, su dati raccolti altrove o divisi
per gruppi di persone, e l'esame di ciò su cui il modello si basa.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un modello può indovinare moltissimo e farlo per la ragione sbagliata: il
  cavallo Hans leggeva i movimenti di chi lo interrogava, il riconoscitore di
  lupi guardava la neve. Contare quante volte ha ragione non basta a
  smascherarlo; serve guardare su che cosa si basa, ed è questo il compito
  dell’interpretabilità.
- Dentro un modello non c'è un programma da leggere, ma milioni di numeri che
  nessuno ha scritto a mano e che il modello ha ricavato dagli esempi.
- Una spiegazione si chiede per potersi fidare, per trovare i difetti, per
  equità, per scoprire cose nuove e perché la legge lo richiede. Quale
  spiegazione sia buona dipende da chi la riceve: al cliente serve sapere che
  cosa cambiare, all'ingegnere quali colonne contano di più, all'ufficio che
  vigila sulle banche serve la garanzia che il sistema non discrimini. Chi
  chiede «perché?» vuole un confronto («perché a me no e a lui sì?»), una o due
  cause e non tutte, e la possibilità di fare altre domande.
- Tre domande ordinano tutti i metodi del capitolo: il modello si legge da sé o
  va interrogato dopo? Vuoi capire il modello intero o una risposta sola? Lo
  strumento serve un solo tipo di modello o va bene per qualunque modello? Poi
  c'è una quarta domanda, che spiega perché due metodi possano discordare: vuoi
  spiegare il modello o il mondo? Se due colonne dicono quasi la stessa cosa e
  il modello ne usa una sola, chi spiega il modello assegna tutto a quella
  colonna e zero all'altra, mentre chi spiega il mondo divide a metà. Nessuno
  dei due sbaglia, perché rispondono a domande diverse.
- Una spiegazione può essere convincente e falsa nello stesso tempo, come
  quella del telecronista che spiega il tiro senza essere mai stato nella
  testa del calciatore. «Mi convince» e «è vera» sono due cose diverse, e la
  prima senza la seconda è pericolosa, perché ci porta a fidarci di un modello
  che non lo merita. Per distinguerle non basta guardare: bisogna provare a far
  fallire la spiegazione.
- Il dibattito: si crede che un modello chiaro sia per forza meno bravo di uno
  oscuro, ma sui dati in tabella questo scambio spesso non c'è (sui fiori
  dell'esempio un albero con una domanda in più indovina quanto la foresta, e
  resta leggibile). Per le decisioni ad alta posta in gioco (giustizia,
  sanità, credito) Cynthia Rudin sostiene quindi che sia meglio usare un
  modello trasparente, invece di aggiungere una spiegazione a una scatola nera.
  Su fotografie, testi e suoni le reti profonde restano le più brave, e si
  possono spiegare dopo oppure costruire leggibili fin dal progetto; la
  spiegazione dopo è oggi la strada più seguita.
- L'effetto Rashomon: modelli quasi ugualmente bravi possono basarsi su
  colonne diverse, quindi la spiegazione di un modello descrive quel modello,
  e l'importanza vera di una colonna è un intervallo sui modelli buoni. Se i
  modelli buoni sono tanti, è probabile che uno di essi sia semplice da
  leggere.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un modello accurato può esserlo per la ragione sbagliata (effetto *Clever
  Hans*, la neve al posto del lupo): l'accuratezza aggregata non rivela le
  correlazioni spurie (*shortcut learning*), che emergono invece con le prove
  fuori distribuzione e con l'interpretabilità.
- Le ragioni per spiegare sono la fiducia, il debug, l'equità, la scoperta
  scientifica e gli obblighi normativi (il GDPR, letto dalla Corte di
  giustizia nel 2025 come diritto a conoscere la procedura e i principi
  applicati al proprio caso; l'art. 86 dell'AI Act per i sistemi ad alto
  rischio). La spiegazione «buona» dipende dal destinatario: sviluppatore,
  utente finale e regolatore vogliono cose diverse. Le spiegazioni umane
  (Miller) sono contrastive, selezionate, causali più che probabilistiche, e
  sociali.
- Tre assi ordinano il campo: intrinseca vs post-hoc, globale vs locale,
  model-specific vs model-agnostic. Sono in gran parte indipendenti, salvo che
  l'interpretabilità intrinseca è sempre specifica del modello. Agli assi si
  affianca una domanda che non è un asse, ma decide quale risposta sia
  corretta: si sta spiegando il modello o il fenomeno? Con due colonne quasi
  ridondanti, di cui il modello usa soltanto una, la spiegazione del modello
  attribuisce tutto alla colonna usata, quella del fenomeno ripartisce il
  merito fra le due.
- Plausibilità ≠ fedeltà: una spiegazione post-hoc può convincere senza
  aderire al modo in cui il modello decide. È il rischio di ogni descrizione
  costruita a decisione presa, e cresce quando si legge non il modello vero ma
  una sua copia semplificata.
- Il dibattito: Rudin invita a usare modelli interpretabili per le decisioni
  ad alto rischio, invece di spiegare scatole nere; sui dati non strutturati il
  post-hoc è la via più usata, accanto alle reti interpretabili per
  costruzione (lo strato di prototipi). In ogni caso servono spiegazioni
  valutate con rigore (Doshi-Velez & Kim), e non rassicurazioni qualitative.
- Effetto Rashomon (Breiman): il Rashomon set (l'insieme dei modelli entro
  una soglia dall'ottimo) è spesso grande, e in quel caso contiene
  probabilmente modelli semplici (Semenova, Rudin, Parr); l'importanza di una
  variabile va letta come model class reliance, l'intervallo sul set
  (Fisher, Rudin, Dominici).
```

`````
