---
titolo_ricerca: "Topologie multi-agente: supervisore, catena, gerarchia"
descrizione: "Come si collegano più agenti: rete centralizzata, decentralizzata
  o distribuita, supervisore e lavoratori, catena, gerarchia e lavagna
  condivisa."
---
# Chi parla con chi: le topologie del coordinamento

Il primo disegno mostra una rete **centralizzata**: un nodo al centro e tutti
gli altri collegati soltanto a lui, come i raggi di una ruota. Il secondo
mostra una rete **decentralizzata**, formata da tanti piccoli centri di quel
tipo collegati fra loro. Il terzo mostra una rete **distribuita**, cioè una
maglia senza centri, in cui ogni nodo può raggiungere ogni altro per molte
strade diverse, come gli incroci di una città. I tre disegni, senza alcuna
formula, formano la prima figura del primo di undici memorandum che Paul Baran,
ingegnere della RAND Corporation, pubblica nell'agosto del 1964. L'argomento
dei memorandum è come costruire una rete di comunicazione che continui a
funzionare anche dopo che una parte dei suoi nodi è stata distrutta.

Con gli stessi apparati si possono costruire tutte e tre le reti, eppure,
quando una parte dei nodi viene distrutta, le tre reti reagiscono in modo molto
diverso. La domanda che Baran pone al lettore riguarda quindi la forma da dare
alla rete, più che il numero di apparati che servono.

La stessa domanda si pone per una squadra di agenti. La {doc}`sezione sul costo
del coordinamento <costo-del-coordinamento>` si chiudeva su una differenza fra
due modi di farli comunicare. Con una trascrizione condivisa, in cui ogni
agente legge tutti gli interventi degli altri, il numero di token letti cresce,
a parità di iterazioni, con il quadrato del numero di agenti; con contesti
separati, in cui ogni agente legge soltanto i messaggi che lo riguardano,
cresce in proporzione al numero di agenti. Il divario si allarga quanto più la
squadra è numerosa, eppure fra i due casi non cambiano né il modello né il
numero dei partecipanti: [cambia chi legge i messaggi di chi, cioè la
topologia]{.pt-matita}.

La parola «topologia», però, ha due sensi affini. Nella {doc}`pagina
d'apertura del capitolo <overview>` l'aggettivo «topologica» descriveva la
regola degli storni, quella che conta i vicini invece di misurarne la distanza
in metri. Qui «topologia» ha un senso più comune, cioè la forma dello schema:
chi è collegato a chi. I due sensi hanno la stessa radice, perché
in entrambi si guarda la struttura dei collegamenti e non le distanze, ma vanno
tenuti distinti: la regola degli storni non ha niente a che fare con le cinque
forme che seguono.

## Il sistema è un grafo

Per rappresentare il sistema basta lo strumento più semplice, il grafo: i
nodi sono gli agenti e gli archi sono i canali di comunicazione. Un arco non
indica che due agenti *possono* scriversi, perché dentro un programma ogni
agente può scrivere a qualunque altro, e basta una riga di codice. Indica che,
in quel progetto, quei due agenti *si scrivono*, e gli altri no. [La topologia
è dunque un vincolo che il progettista impone, e il suo valore sta in ciò che
vieta]{.pt-matita}.

Su un grafo si misurano tre grandezze, le stesse che guidano il progetto di una
rete di calcolatori. La prima è la strada che l'informazione deve percorrere
per arrivare dove serve; la seconda è il carico che grava sul nodo più
sollecitato; la terza è ciò che resta in funzione se quel nodo si ferma.
Quando i collegamenti sono pochi, ogni topologia è un compromesso fra queste
tre grandezze.

`````{tab} Elementare

Venti persone devono organizzare una festa. Per capire se si sono organizzate
bene, puoi farti tre domande.

La prima domanda è: quante persone deve attraversare una notizia prima di
arrivare a tutti? Se c'è un organizzatore che chiama gli altri uno per uno,
bastano sempre due passaggi, da chi ha la notizia all'organizzatore e
dall'organizzatore a ciascuno degli altri. Se invece ognuno telefona soltanto
al successivo, come in una catena di sant'Antonio, per andare dal primo
all'ultimo servono diciannove telefonate, una dopo l'altra, e la sera prima
della festa chi sta in fondo non sa ancora niente.

La seconda domanda è: quanto lavora chi lavora di più? Nel primo caso
l'organizzatore fa diciannove telefonate, e gli altri una a testa. Nel secondo
caso nessuno ne fa più di due. Con l'organizzatore la notizia passa per
pochissime mani, ma tutta la fatica ricade su una persona sola.

La terza domanda è la più sgradevole: che cosa succede se la persona più carica
prende l'influenza? Nel primo caso non passa più nessuna notizia, e diciannove
persone che non si parlano fra loro restano all'oscuro di tutto. Nel secondo
caso la catena si spezza in due tronconi, ma metà del gruppo, quella che nella
catena viene prima del malato, la notizia l'ha ricevuta comunque.

Nessuna delle due organizzazioni è migliore in assoluto, perché ciascuna ottiene
una delle tre cose rinunciando alle altre due. A decidere come andrà la serata
è questa scelta, e non il numero degli invitati.

Questo compromesso, però, non vale sempre: è obbligato soltanto in queste due
organizzazioni e in tutte quelle in cui fra due persone qualsiasi esiste una
strada sola, cioè un solo giro di telefonate che porta dall'una all'altra.

Se si accetta di dare a ciascuno una o due telefonate in più, così che fra due
persone le strade diventino parecchie, il compromesso non è più obbligato, e si
possono avere tutte e tre le cose insieme. Più avanti lo mostreranno i numeri:
una rete a maglia risulterà migliore di un organigramma su tutte e tre le
domande. È per questo che Baran ha disegnato tre reti, e non due.

`````

`````{tab} Superiore

Sia $G = (V, E)$ il grafo di comunicazione, sia $A \subseteq V$ l'insieme dei
suoi $N$ agenti ($A = V$ in tutte le topologie tranne la lavagna, il cui centro
non è un agente) e sia $d(u,v)$ la lunghezza del cammino minimo fra due nodi.
Definiamo le tre grandezze come segue:

$$
\mathrm{diam}(G) = \max_{u,v \in V} d(u,v),
\qquad
\Delta(G) = \max_{v \in V} \deg(v),
\qquad
\ell(v) = \frac{\bigl|\{\{s,t\} \subseteq A : v \in \mathrm{sp}(s,t)\}\bigr|}
{\binom{N}{2}},
$$

dove $\mathrm{diam}(G)$ è il diametro, cioè il più lungo dei cammini minimi,
che misura quanti passaggi servono nel caso peggiore; $\Delta(G)$ è il grado
massimo, cioè il numero di canali che fanno capo al nodo più connesso;
$\ell(v)$ è il carico del nodo, cioè la frazione di coppie di agenti $\{s,t\}$
per le quali almeno un cammino minimo $\mathrm{sp}(s,t)$ attraversa $v$ senza
averlo come estremo. Il carico è una versione semplificata della centralità di
intermediazione (la *betweenness*), da cui differisce in due punti: conta le
coppie invece di pesarle con la frazione dei loro cammini minimi che passa per
$v$, e le normalizza sul totale $\binom{N}{2}$ delle coppie di agenti, anziché
sulle sole coppie che escludono $v$.

La fragilità del grafo si misura con $\kappa(G)$, la connettività per vertici,
cioè il numero di nodi che bisogna rimuovere perché il grafo si spezzi. Negli
alberi e nelle stelle si ha $\kappa(G) = 1$, e ogni nodo interno è un punto di
articolazione. Per distinguere fra loro grafi che hanno tutti $\kappa(G) = 1$
serve quindi una misura graduata, che più avanti calcoleremo in codice sulle
cinque forme. Detto $v^{*} = \arg\max_v \ell(v)$ il nodo più carico, la
**connettività residua** è la frazione di coppie di agenti ancora collegate
dopo la sua rimozione:

$$
\mathrm{res}(G) \;=\;
\frac{\bigl|\{\{s,t\} \subseteq A \setminus \{v^{*}\} :
s \text{ e } t \text{ collegati in } G - v^{*}\}\bigr|}
{\binom{|A \setminus \{v^{*}\}|}{2}},
$$

dove $G - v^{*}$ è il grafo privato di quel nodo e dei suoi archi. Il programma
stamperà anche il carico del nodo più sollecitato, $\ell(v^{*}) = \max_v
\ell(v)$. Mentre $\kappa$ dice quanti nodi bisogna togliere per spezzare il
grafo, $\mathrm{res}$ dice quanto ne resta collegato quando si toglie il più
carico.

Sugli alberi le tre grandezze non sono indipendenti, ed è questo a rendere il
progetto non banale. Un albero ha in tutto $N-1$ archi, e con così pochi archi
non c'è margine: per abbassare il diametro occorre concentrare gli archi su
qualche nodo, e questo alza $\Delta$ e $\ell$. Il legame si esprime con una
disuguaglianza. Un albero di diametro $2k$ ha un centro da cui ogni nodo dista
al più $k$; se il grado massimo è $\Delta$, i nodi a distanza $i \ge 1$ dal
centro sono al più $\Delta(\Delta-1)^{i-1}$, e quindi

$$
N \;\le\; 1 + \Delta \sum_{i=0}^{k-1} (\Delta-1)^{i},
$$

che è il limite di Moore per gli alberi: a $N$ fissato, un diametro più basso
obbliga ad alzare $\Delta$. Per la stella, che ha $k = 1$, la disuguaglianza
dà $\Delta \ge N-1$.

Nelle topologie ad albero il cammino fra due nodi è unico, per cui $\ell(v)$
coincide con la frazione di coppie che la rimozione di $v$ separa. In una rete
di calcolatori un valore alto di $\ell(v)$ indica un instradatore congestionato;
in una squadra di agenti indica una finestra di contesto che deve contenere
tutto ciò che transita per quel nodo. Per un agente il limite è più severo che
per un instradatore, e per due ragioni. La prima è che la qualità della lettura
degrada già prima della lunghezza dichiarata, come misura RULER nella
{doc}`sezione sul contesto </IngegneriaLLM/context-engineering>`: nel 2024, di
diciassette modelli che dichiaravano almeno 32.000 token, solo la metà
manteneva prestazioni soddisfacenti a quella lunghezza {cite}`hsieh2024ruler`.
La seconda è che il testo che sta nel mezzo del contesto viene letto peggio,
un effetto noto come *lost in the middle* {cite}`liu2024lost`.

Il vincolo vale per gli alberi, cioè per la famiglia di grafi connessi con il
minor numero di archi, e non per i grafi in generale: discende da $|E| = N-1$,
e non dalle definizioni di $\mathrm{diam}$, $\Delta$ e $\ell$. Concedendo
qualche arco in più il compromesso cessa di essere obbligato, come mostrerà
l'esempio dell'ipercubo $Q_4$.

`````

Le cinque forme di coordinamento che si incontrano nella pratica sono
affiancate nella {numref}`fig-multiagente-topologie`.

```{figure} ../figures/multiagente-topologie.svg
:name: fig-multiagente-topologie
:alt: "Cinque piccoli grafi affiancati ed etichettati: supervisore e lavoratori (una stella con il supervisore in cima e tre lavoratori sotto, tutti collegati a lui e non fra loro), catena (quattro nodi in fila con frecce a senso unico), gerarchia (un albero con radice, due nodi intermedi e quattro foglie), lavagna condivisa (quattro nodi collegati da frecce bidirezionali a un rettangolo centrale e a nient'altro), mercato (un banditore collegato a tre offerenti, con una linea tratteggiata verso due di loro e una freccia piena verso il terzo, quello a cui il compito viene assegnato)."
:width: 85%

Le cinque topologie di coordinamento, in ordine di apparizione. Un
supervisore che spezza il compito, lo distribuisce e lo ricompone; una
catena in cui ognuno passa il lavoro al successivo ed esce di scena; una
gerarchia, cioè supervisori di supervisori; una lavagna su cui tutti
scrivono e da cui tutti leggono, senza rivolgersi a nessuno; un mercato, in
cui chi ha un lavoro da far fare lo mette a bando e lo assegna a chi si offre.
Nelle prime tre chi parla con chi lo decide il progettista; nelle ultime due no.
```

## Supervisore e lavoratori

In questa topologia un agente, il supervisore, riceve il compito, lo scompone,
distribuisce le parti ai lavoratori, ne raccoglie i risultati e li ricompone,
mentre i lavoratori non comunicano fra loro. È la rete centralizzata di Baran,
che nel linguaggio dei grafi si chiama **stella**. È anche la forma più
semplice da realizzare, perché la si ottiene appena un programma interroga un
modello più volte di seguito: il programma fa da centro, e ogni chiamata al
modello fa da lavoratore. Ha questa forma anche la squadra presentata
nell'apertura del capitolo: un agente coordina, uno scrive il codice, uno
controlla se è sicuro eseguirlo, e gli ultimi due non si scrivono mai
{cite}`wu2024autogen`.

Il vantaggio principale della stella è il controllo: esiste un solo posto che
fa fede su come sta andando il compito. Chi
cerca un errore ha un registro da leggere, invece di una conversazione da
ricostruire, e chi vuole fermare il lavoro prima che faccia danni sa dove
mettere il controllo che sbarra la strada.

`````{tab} Elementare

In un cantiere, il supervisore è il capo cantiere. Legge il progetto, dice al
muratore di costruire la parete e all'elettricista di passare i cavi, e alla
fine controlla che i due lavori combacino. Il muratore e l'elettricista non si
parlano: se serve una modifica, passa da lui, e nessuno dei due perde tempo
dietro al lavoro dell'altro.

Il vantaggio è che, quando qualcosa non torna, c'è una persona sola a cui
chiedere che cosa sta succedendo. Lo svantaggio è che tutto passa da quella
persona, e la sua giornata ha ventiquattro ore come quella degli altri. Con tre
operai questa organizzazione funziona benissimo; con trenta, il capo cantiere
passa la giornata ad ascoltare rapporti, e non gli resta il tempo per decidere.

Il rimedio sta nel modo in cui gli operai gli parlano. Invece di raccontare,
ciascuno compila un modulo di tre righe: che cosa è fatto, che cosa manca, che
cosa serve. Se ognuno dei trenta operai parla per otto minuti, il capo cantiere
passa quattro ore della sua giornata ad ascoltare; se ognuno parla per un
minuto e mezzo, il tempo scende a quarantacinque minuti, cioè quanto gli
porterebbero via cinque o sei operai lasciati liberi di raccontare. Gli
operai, però, restano trenta e lavorano quanto prima: è cambiato soltanto il
tempo che il capo passa ad ascoltarli.

Resta però un problema che nessun modulo risolve: se il capo cantiere si
ammala, il cantiere non rallenta, ma si ferma del tutto.

`````

`````{tab} Superiore

Con $N$ lavoratori, e quindi $N+1$ nodi in tutto contando il supervisore, la
stella ha $\mathrm{diam}(G) = 2$ e $\Delta(G) = N$, con il centro collegato a
tutti e ogni altro nodo collegato soltanto al centro. Il costo che pesa di più
dipende da ciò che scorre negli archi, più che dal loro numero: il supervisore
riceve $N$ rapporti e, se ciascuno è lungo $\bar{m}$ token, la sua finestra di
contesto cresce come

$$
c_{\text{sup}}(N) \;=\; c_0 + N\,\bar{m},
$$

dove $c_0$ è la lunghezza del contesto iniziale. La crescita è lineare in $N$,
e non quadratica come con la trascrizione condivisa: è questo il guadagno della
stella, e deriva dal fatto che i lavoratori non leggono i messaggi gli uni
degli altri. La crescita lineare, però, grava tutta su un solo nodo. Ad
esempio, con $N = 30$ lavoratori che inviano rapporti di $\bar{m} = 800$ token,
la finestra del supervisore contiene 24.000 token di rapporti prima di
qualunque ragionamento.

La contromisura consiste nel comprimere i rapporti all'ingresso, imponendo ai
lavoratori un formato di risposta rigido: uno schema, e non prosa libera. Nella
formula, portare $\bar{m}$ da 800 a 150 token equivale a ridurre di oltre
cinque volte il numero dei lavoratori, senza togliere nulla alla capacità di
lavoro della squadra.

`````

Gli svantaggi si concentrano tutti sullo stesso nodo. Il supervisore è insieme
il collo di bottiglia, perché ogni decisione deve aspettare il suo turno, e il
**punto singolo di rottura** (*single point of failure*): se sbaglia lui,
nessun altro può accorgersene, perché ogni lavoratore vede soltanto la propria
parte. Al di sotto di una certa dimensione della squadra la stella è quasi
sempre la scelta giusta; [al di sopra, la stella non si allarga, si
spezza]{.pt-matita}.

## La catena

Nella catena ogni agente riceve il lavoro dal precedente, svolge la sua parte,
lo passa al successivo ed esce di scena: chi estrae i dati li passa a chi li
analizza, e questi a chi scrive il rapporto. In inglese questo schema si chiama
*handoff*, cioè «passaggio di consegne». È la forma più semplice che esista:
una fila, senza scorciatoie e senza modo di tornare indietro. I vantaggi sono
due. Il primo è proprio la semplicità, perché non c'è niente da coordinare:
l'ordine della fila *è* il programma. Il secondo è che il contesto di ciascun
agente resta pulito: nessuno legge le conversazioni degli altri, ognuno vede
soltanto la propria parte, e le finestre restano le più corte fra tutte e
cinque le forme. Lo svantaggio sta nell'impossibilità di tornare indietro: un
errore commesso a un passaggio arriva fino in fondo, senza che nessuno a valle
se ne accorga.

`````{tab} Elementare

La catena funziona come il telefono senza fili, con la differenza che questa
volta i bambini non giocano, ma lavorano. Il primo raccoglie i dati e li passa
al secondo; il secondo li analizza e passa il risultato al terzo; il terzo
scrive il rapporto. Come nel gioco, soltanto il primo ha visto l'originale.

Da questo fatto dipende tutto il resto. Se al secondo passaggio qualcuno
capisce male una cosa, l'errore arriva all'ultimo bambino come se fosse un
dato di partenza, e in fondo alla fila nessuno può accorgersene: per farlo
bisognerebbe avere in mano il foglietto iniziale, e chi sta in fondo non l'ha
mai avuto.

C'è poi un secondo problema: gli errori si moltiplicano. Se ognuno di sei
passaggi riesce novantacinque volte su cento, la fila intera non è affidabile
al novantacinque per cento: la richiesta arriva in fondo intatta poco più di
settantatré volte su cento, cioè fallisce più di una volta su quattro, pur
essendo fatta di partecipanti che non sbagliano quasi mai. E la fila può essere
molto più lunga di tre bambini: con quindici in fila i passaggi sono
quattordici, cioè quattordici occasioni perché la richiesta di partenza si
deformi lungo la strada.

La cosa più sgradevole è che di tutto questo non si vede niente. Con gli
agenti succede proprio così: due agenti che hanno in mente due versioni diverse
del compito continuano a scambiarsi fino in fondo messaggi cortesi e ben
scritti {cite}`cemri2025why`, e il rapporto finale esce pulito, ordinato e
sbagliato.

`````

`````{tab} Superiore

La catena è un cammino, cioè l'albero con fattore di ramificazione $b = 1$: ha
$N-1$ archi, nessun arco all'indietro e $\mathrm{diam}(G) = N-1$.

Poiché la catena non ha archi di ritorno, un errore commesso al secondo passo
arriva al quinto come se fosse un dato di partenza, e a valle nessuno ha modo
di accorgersene, perché nessuno ha visto l'originale. È la composizione
moltiplicativa degli errori nella sua forma peggiore. Ad esempio, con sei passi
corretti ciascuno al 95% e con errori indipendenti fra un passo e l'altro, la
catena intera riesce con probabilità $0{,}95^6 \approx 0{,}74$: fallisce cioè
una volta su quattro, pur essendo composta di agenti che non sbagliano quasi
mai. Il diametro cresce
linearmente con $N$, per cui quindici agenti in sequenza comportano
quattordici passaggi fra il primo e l'ultimo, cioè quattordici occasioni perché
la specifica si deformi lungo il percorso.

Nella tassonomia dei fallimenti osservati in sistemi multi-agente reali questa
famiglia di errori ha un nome, disallineamento fra agenti (*inter-agent
misalignment*), ed è la più insidiosa perché non produce sintomi: due agenti
che hanno in mente due versioni diverse del compito si scambiano fino in fondo
messaggi cortesi e ben formati {cite}`cemri2025why`.

`````

La catena è adatta quando i passi si susseguono per loro natura e ciascuno ha
un suo modo di verificare il risultato, così che il controllo stia dentro
ogni passaggio e non soltanto alla fine. [Senza controlli lungo il percorso,
ogni agente aggiunto alla fila riduce ancora l'affidabilità di ciò che arriva
in fondo]{.pt-matita}.

## La gerarchia

Quando una stella non basta più, la soluzione naturale è annidare più stelle
l'una dentro l'altra: supervisori di supervisori, ciascuno con la propria
piccola squadra. È l'organigramma, cioè lo schema di chi riferisce a chi in
un'azienda o in una scuola. Questa forma permette alla squadra di crescere
molto, per una ragione aritmetica: il numero di sottoposti di ciascun capo si
decide in anticipo, e resta lo stesso comunque cresca il numero di agenti in
fondo.

Nel linguaggio dei grafi l'organigramma si chiama **albero**: il capo supremo è
la **radice**, chi sta in fondo e non ha sottoposti è una **foglia**, e il
numero di sottoposti di ciascun capo è il **fattore di ramificazione** $b$.

`````{tab} Elementare

La fila e l'organigramma hanno la stessa forma, e differiscono soltanto per un
numero. In tutte e due, fra due partecipanti qualsiasi c'è una strada sola;
cambia il numero di persone che riferiscono a ciascuno. Nella fila ne
riferisce una sola, e la fila si allunga senza fine: con quindici agenti i
passaggi sono quattordici. Nell'organigramma ne riferiscono due, o cinque, o
dieci, e la strada si accorcia di colpo, perché a ogni livello il gruppo si
moltiplica.

Facciamo il conto con due sottoposti a testa. Il capo supremo è uno; sotto di
lui ce ne sono due; sotto quei due, quattro; sotto i quattro, otto. Uno più due
più quattro più otto fa quindici: l'organigramma intero sta su quattro livelli.
Adesso manda una persona dell'ultimo livello a parlare con una persona
dell'altra metà: deve salire tre gradini fino al capo supremo e poi riscenderne
tre. Sono sei passaggi invece di quattordici, con le stesse quindici persone.

Il difetto dell'organigramma si vede già a scuola. A ogni livello qualcuno
riassume: la classe discute, e il rappresentante riferisce al consiglio
d'istituto l'essenziale, che sceglie lui. È il modulo di tre righe del capo
cantiere, con una differenza: nel cantiere il passaggio era uno solo, e a
sparire erano le chiacchiere; qui i passaggi sono in fila, e a ogni passaggio
resta fuori qualcosa che contava.

Supponi che a ogni passaggio verso l'alto sopravviva l'ottanta per cento di ciò
che contava. Dopo tre passaggi, in cima arriva l'ottanta per cento dell'ottanta
per cento dell'ottanta per cento, cioè cinquantuno parti su cento. Eppure il
riassunto sembra completo, e chi sta in cima non sa che cosa manca.

Da qui nasce una regola che sorprende: conviene avere pochi livelli, ciascuno
largo. Ogni livello in meno è un riassunto in meno, e le perdite dei riassunti
si moltiplicano fra loro. Al limite, il capo supremo prende quattordici
sottoposti diretti: il riassunto è uno solo, e in cima arrivano ottanta parti
su cento invece di cinquantuno. Quel capo, però, è di nuovo il capo cantiere
che passa la giornata ad ascoltare, e l'organigramma si allarga soltanto
finché la giornata di ciascun capo lo permette.

Quando poi il risultato finale è sbagliato, è difficile capire *dove* lo sia
diventato: la responsabilità si è diluita lungo la scala, e ogni livello può
dire in buona fede di aver fatto la sua parte.

`````

`````{tab} Superiore

La catena e la gerarchia sono entrambe alberi, cioè grafi connessi e aciclici
con $N-1$ archi, in cui fra ogni coppia di nodi esiste un solo cammino; a
distinguerle è il fattore di ramificazione $b$. Con $b = 1$ si ottiene il
cammino, per il quale $\mathrm{diam}(G) = N-1$. Con $b > 1$ e un albero
completo di profondità $D$ si ha $N = (b^{D+1}-1)/(b-1)$, e quindi

$$
D = \log_b\!\bigl(N(b-1)+1\bigr) - 1,
\qquad
\mathrm{diam}(G) = 2D,
\qquad
\Delta(G) = b+1 \;\; (D \ge 2),
$$

dove $D$ è il numero di livelli sotto la radice. Il valore $b+1$ è il grado di
un nodo interno, che ha $b$ figli e un genitore, e diventa il massimo appena
esiste un nodo interno diverso dalla radice; a $D = 1$ l'albero è la stella, e
il grado massimo torna a essere $b$. Il diametro passa così da lineare a
logaritmico in $N$, e in questo sta tutto il guadagno della gerarchia: con
$b = 2$ e $N = 15$ si ha $D = 3$ e $\mathrm{diam}(G) = 6$, contro i $14$ della
catena.

Modelliamo la perdita per riassunto, in modo dichiaratamente grossolano, come
un fattore per livello: se ogni passaggio verso l'alto conserva una frazione
$\lambda \in (0,1)$ dell'informazione rilevante, in cima ne arriva la frazione
$\lambda^{D}$. Il valore di $\lambda$ non si sa misurare su un riassunto in
linguaggio naturale, ma per confrontare due gerarchie basta la forma della
legge. A $N$ fissato, alzare $b$ riduce la profondità $D$, e con essa
migliorano insieme la frazione che arriva in cima, $\lambda^{D}$, e il
diametro, $2D$. Ad esempio, per $N = 15$ e $\lambda = 0{,}8$, con $b = 2$ si
ha $D = 3$ e $\lambda^{D} = 0{,}512$, mentre con $b = 14$ si ha $D = 1$ e
$\lambda^{D} = 0{,}8$.

Preso da solo, questo modello spingerebbe $b$ fino all'assurdo: con $b = N-1$
e $D = 1$ si ricostruisce la stella, con il collo di bottiglia e il punto
singolo di rottura che la rendono insostenibile oltre una certa dimensione. Al
modello manca il carico del singolo supervisore, cioè la finestra
$c_0 + b\,\bar{m}$ già vista per la stella, che cresce linearmente in $b$ e fa
da freno. Ne segue una regola operativa: alzare $b$ finché la finestra di
ciascun supervisore resta gestibile, e abbassare $D$ di conseguenza. È il
contrario di ciò che suggerisce l'istinto organizzativo.

Il secondo costo è che la gerarchia rende difficile l’assegnazione del merito
(e della colpa). Per attribuire un esito sbagliato a un nodo bisogna
ripercorrere all'indietro tutti i riassunti, ma sono proprio i riassunti ad
aver cancellato l'informazione che servirebbe. È lo stesso problema di
*credit assignment* che, nel reinforcement learning multi-agente, si
affronta con la scomposizione del valore, di cui tratta la sezione su
{doc}`imparare insieme <imparare-insieme>`.

`````

Le tre forme viste finora descrivono squadre di agenti reali, e conviene quindi
misurarle invece di ragionare a intuito. Costruiamo in codice cinque forme: le
tre già descritte, la lavagna (un foglio comune su cui tutti scrivono,
presentata fra poco) e una forma che serve soltanto da termine di paragone. Per
ciascuna calcoliamo quattro numeri: le tre grandezze del grafo più una.

Il **diametro** misura la prima grandezza, cioè quanti passaggi compie una
notizia nel caso peggiore. Il **grado massimo** misura la seconda nella forma
più concreta, cioè quanti interlocutori diretti ha chi ne ha di più. Il
**carico** guarda la seconda grandezza da un altro lato, e misura quanto un
nodo fa da tramite: quale frazione di tutte le coppie di agenti ha un cammino
minimo che passa da lui, senza che lui sia uno dei due. La **connettività
residua** misura la terza grandezza, cioè quale quota delle coppie riesce
ancora a comunicare dopo che il nodo più carico si è fermato; se vale zero, non
comunica più nessuno.

Si noti che i quattro numeri non si leggono tutti nello stesso verso: per il
diametro, il grado massimo e il carico è preferibile un valore basso, per la
connettività residua un valore alto.

Le prime quattro forme hanno quindici agenti ciascuna: è la stessa squadra,
organizzata secondo schemi diversi. La quinta è la rete che Baran disegnava per
terza e che finora è rimasta da parte, cioè una maglia in cui ogni nodo ha più
strade per raggiungere ogni altro.

Di questa maglia usiamo la versione più strutturata, l’**ipercubo** $Q_4$, cioè
il cubo portato a quattro dimensioni. Ha sedici nodi, uno per ogni numero da 0
a 15 scritto in binario con quattro cifre (il modo in cui contano i computer),
e un arco fra due numeri che differiscono in una cifra sola. Ogni agente ha
esattamente quattro vicini, nessuno sta più al centro degli altri, e gli archi
sono trentadue. Gli agenti sono quindi sedici e non quindici, perché $2^4$ non
si può ridurre a quindici nodi; d'altra parte, un agente in più su quindici è
troppo poco per spiegare le differenze nei numeri che seguono.

```python
import numpy as np

INF = 10**6


def distanze(A):
    """Cammini minimi fra tutte le coppie (Floyd-Warshall), grafo non pesato."""
    D = np.where(A == 1, 1, INF)
    np.fill_diagonal(D, 0)
    for k in range(len(A)):
        D = np.minimum(D, D[:, k, None] + D[None, k, :])
    return D


def grafo(n, archi):
    A = np.zeros((n, n), dtype=int)
    for i, j in archi:
        A[i, j] = A[j, i] = 1
    return A


def metriche(A, agenti):
    """Diametro fra agenti, grado massimo, carico del nodo piu' sollecitato
    (frazione di coppie con un cammino minimo che lo attraversa) e frazione
    di coppie ancora collegate dopo averlo tolto."""
    D = distanze(A)
    coppie = [(s, t) for i, s in enumerate(agenti) for t in agenti[i + 1:]]
    carico = [sum(1 for s, t in coppie
                  if v not in (s, t) and D[s, v] + D[v, t] == D[s, t]) / len(coppie)
              for v in range(len(A))]
    v = int(np.argmax(carico))                       # il nodo piu' sollecitato
    Dv = distanze(np.delete(np.delete(A, v, 0), v, 1))
    resta = [a - (a > v) for a in agenti if a != v]   # indici dopo la rimozione
    vive = sum(1 for i, s in enumerate(resta) for t in resta[i + 1:]
               if Dv[s, t] < INF)
    n = len(resta)
    return (max(D[s, t] for s, t in coppie), A.sum(axis=1).max(),
            carico[v], vive / (n * (n - 1) / 2))


N = 15  # quindici agenti in tutte le topologie ad albero: stessa squadra, forme diverse
stella = grafo(N, [(0, i) for i in range(1, N)])
catena = grafo(N, [(i, i + 1) for i in range(N - 1)])
albero = grafo(N, [(i, 2*i + 1) for i in range(7)] + [(i, 2*i + 2) for i in range(7)])
lavagna = grafo(N + 1, [(N, i) for i in range(N)])   # il nodo N e' la lavagna

# La terza rete di Baran, la maglia: ipercubo a 4 dimensioni. Sedici agenti,
# arco fra due numeri che in binario differiscono per una sola cifra.
ipercubo = grafo(16, [(i, i ^ (1 << b))
                      for i in range(16) for b in range(4) if i < (i ^ (1 << b))])

print(f"{'topologia':10} {'diametro':>9} {'grado max':>10} {'carico':>7} {'residua':>8}")
for nome, A, agenti in [("stella", stella, list(range(N))),
                        ("catena", catena, list(range(N))),
                        ("albero", albero, list(range(N))),
                        ("lavagna", lavagna, list(range(N))),
                        ("ipercubo", ipercubo, list(range(16)))]:
    d, g, c, r = metriche(A, agenti)
    print(f"{nome:10} {d:9d} {g:10d} {c:6.0%} {r:7.0%}")

# La tabella stampa solo il nodo piu' carico. Nell'albero conviene guardarli
# tutti, perche' il primo della classe non e' quello che ci si aspetta.
D = distanze(albero)
coppie = [(s, t) for s in range(N) for t in range(s + 1, N)]
carico = [sum(1 for s, t in coppie
              if v not in (s, t) and D[s, v] + D[v, t] == D[s, t]) / len(coppie)
          for v in range(N)]
print(f"\nalbero: radice {carico[0]:.0%}, capo intermedio {carico[1]:.0%}, "
      f"foglia {carico[7]:.0%}")
```

```text
topologia   diametro  grado max  carico  residua
stella             2         14    87%      0%
catena            14          2    47%     46%
albero             6          3    54%     37%
lavagna            2         15   100%      0%
ipercubo           4          4    21%    100%

albero: radice 47%, capo intermedio 54%, foglia 0%
```

La tabella si presta a quattro letture, e l'ultima rimette in discussione le
prime tre.

La prima lettura riguarda la stella, che ottiene il diametro più basso
possibile fra le forme con pochi collegamenti: due passaggi, da un lavoratore
al centro e dal centro a un altro lavoratore. In cambio concentra l'87% del
traffico su un nodo solo e ha una connettività residua nulla: se quel nodo si
ferma, non resta niente. Il carico è dell’87% e non del 100% perché, quando è
il centro stesso a parlare con qualcuno, quella conversazione non conta come
traffico *di passaggio*, e queste conversazioni sono quattordici delle
centocinque coppie possibili. La lavagna, che ha lo stesso diametro, arriva
invece al 100%: il foglio comune sta nel mezzo di ogni scambio, perché non
parla mai di propria iniziativa.

La seconda lettura riguarda l'organigramma, che non è migliore della catena né
per il carico (54% contro 47%) né per ciò che resta in funzione (37% contro
46%). È migliore soltanto per il diametro, sei contro quattordici: la gerarchia
accorcia le distanze, ma non rende la squadra più robusta.

La terza lettura riguarda il nodo più carico dell'organigramma, che è un capo
intermedio e non il capo supremo, con il 54% del traffico contro il 47%.
Il programma lo mostra calcolando il carico di ogni nodo dell’albero, e la
ragione si vede contando le coppie. Il capo supremo sta in mezzo soltanto fra
chi si trova nella metà sinistra e chi si trova nella metà destra: sette per
sette fa 49 coppie su 105. Un capo intermedio sta in mezzo fra ciascuno dei sei
nodi che ha sotto di sé e gli otto che stanno fuori dal suo ramo, cioè 48
coppie, e in più fra i due gruppi da tre che ha sotto, altre 9 coppie: in tutto
57 su 105. Per chi progetta squadre di agenti ne segue che il ruolo da
irrobustire per primo non è quello del capo supremo.

L'ultima lettura riguarda l’ipercubo, che è migliore dell'organigramma a due
sottoposti in tutte e tre le grandezze insieme: diametro quattro contro sei,
carico 21% contro 54%, connettività residua 100% contro 37%, cioè togliendo il
nodo più carico non si scollega nessuno. Lo svantaggio è un collegamento in
più sul nodo più connesso, quattro invece di tre; il collegamento in più,
però, riguarda tutti i nodi, perché nell'ipercubo tutti hanno quattro
collegamenti, mentre nell'albero ne hanno tre soltanto i sei capi intermedi, il
capo supremo ne ha due e le otto foglie uno.

Contiamo i collegamenti in tutto. Se si sommano i collegamenti di ciascun nodo,
ogni collegamento entra nella somma due volte, una per ciascuno dei due nodi
alle sue estremità, e il totale va quindi diviso per due. Nell'albero la somma
è due (il capo supremo) più tre per sei (i capi intermedi) più uno per otto (le
foglie), cioè ventotto, e divisa per due dà quattordici collegamenti.
Nell'ipercubo la somma è quattro per sedici, cioè sessantaquattro, e divisa per
due dà trentadue collegamenti: più del doppio.

Il vantaggio dell'ipercubo ha una ragione strutturale: in uno schema
simmetrico, in cui la rete vista da un nodo è uguale a quella vista da
qualunque altro, nessuno sta più al centro degli altri, per cui il traffico si
ripartisce da sé, e con più strade fra ogni coppia la rimozione di un nodo non
spezza niente. [Il compromesso fra le tre grandezze vale per chi vuole usare
pochi collegamenti, e non è una legge]{.pt-matita}: nasce dal fatto che fra due
partecipanti c'è una strada sola, e chi sta su quella strada ne porta tutto il
traffico.

Se la maglia è migliore dell'organigramma in tutte e tre le grandezze, perché
nella pratica si usano altre forme? La ragione è che i nodi di Baran erano
macchine che smistavano messaggi, mentre i nostri sono agenti che leggono e
scrivono. Per un agente un collegamento in più non è un cavo da stendere una
volta per tutte, ma altro testo da leggere e da scrivere a ogni iterazione. Se
a ogni iterazione ciascun agente scrive ai suoi vicini e legge i messaggi che
gli arrivano, ogni collegamento porta due messaggi, uno per verso, e il testo
letto in un'iterazione è proporzionale al numero di collegamenti:
sessantaquattro messaggi nell'ipercubo, ventotto nell'organigramma, cioè più
del doppio per lo stesso lavoro.

La crescita del testo, però, non è quella esplosiva della trascrizione
condivisa, in cui sedici agenti che leggessero tutti gli altri leggerebbero
duecentoquaranta messaggi in un'iterazione. Inoltre a ciascun agente ne
arrivano pochi, quattro, meno dei quattordici che arrivano al centro di una
stella. Il limite principale
della maglia è un altro: nessun nodo vede l'insieme. Un'informazione impiega
fino a quattro iterazioni per attraversare la maglia, e ogni iterazione
richiede sedici chiamate al modello. Alla fine, poi, nessun agente detiene la
risposta, e gli agenti devono mettersi d'accordo su quale sia: è il problema
trattato nella {doc}`sezione su protocolli e consenso <protocolli-e-consenso>`.

Baran poteva moltiplicare i collegamenti perché la sua rete doveva soltanto far
passare i messaggi, e un cavo in più non aggiungeva lavoro a nessuno; una
squadra di agenti, invece, deve anche decidere. Per questo le forme usate nella
pratica, cioè le tre viste fin qui e le due che seguono, sono varianti dei
primi due disegni di Baran e mai del terzo.

## La lavagna condivisa

Le prime tre topologie hanno un tratto in comune: il progettista decide chi
parla con chi, e lo decide prima che il sistema entri in funzione. Le due
topologie che restano rinunciano a questa decisione, e in cambio ottengono
qualcosa che un grafo fissato in anticipo non può dare: si possono aggiungere
agenti senza toccare gli altri, e si può assegnare il lavoro mentre il sistema
è in funzione.

Nella prima, la **lavagna condivisa**, nessun agente scrive a un altro. C'è un
foglio comune, la lavagna, che tutti leggono e su cui tutti scrivono: un agente
vi scrive un'ipotesi, un altro la vede comparire e reagisce, un terzo la
corregge. Nessun agente sa chi siano gli altri, e non ha bisogno di saperlo;
una parte separata del programma decide, iterazione dopo iterazione, a quale
agente tocca agire.

Questa architettura nasce all'interno di un sistema per il riconoscimento del
parlato, e il motivo per cui nasce proprio lì riassume in piccolo il problema
che risolve (il riconoscimento del parlato ha poi un capitolo a sé,
{doc}`Speech Recognition </SpeechRecognition/overview>`).

Per riconoscere il parlato bisogna far collaborare conoscenze di natura
eterogenea, nessuna delle quali è affidabile da sola: com'è fatto il suono,
come si dividono le sillabe, quali parole esistono, in che ordine si
susseguono, che cosa ha senso dire in quel contesto. L'analisi del suono
propone parole plausibili ma sbagliate, la grammatica scarta le sequenze
impossibili, e la conoscenza del significato sa che in quel dominio si parla di
computazione e non di cucina. Soprattutto, non esiste un ordine giusto in cui
interpellarle: a volte è un frammento di suono chiaro a far partire tutto, a
volte è una parola riconosciuta a metà frase a permettere di indovinare quelle
intorno. Una catena di montaggio dovrebbe fissare quell'ordine in
anticipo, mentre la lavagna non lo fissa.

Il sistema si chiama **Hearsay-II** e fu costruito alla Carnegie Mellon
University di Pittsburgh, nell'ambito di un programma di ricerca di cinque anni
sulla comprensione del parlato. Il programma era finanziato dalla DARPA,
l'agenzia del Dipartimento della difesa statunitense che sostiene la ricerca a
lungo termine. Lo descrive un articolo di rassegna del 1980 di Lee Erman e
colleghi {cite}`erman1980hearsay`.

Il sistema doveva capire frasi pronunciate di seguito e senza pause, che
servivano a interrogare una raccolta di riassunti di articoli di informatica, e
disponeva di un vocabolario di 1011 parole. Su ventitré frasi di prova, mai
sentite prima, fraintese il senso di due, cioè ne capì il novantuno per cento.
L'articolo dà un secondo numero, la percentuale delle frasi con almeno una
parola sbagliata, anche quando l'errore non cambia il senso: è il diciannove
per cento, che su ventitré frasi non corrisponde a un numero intero. Su così
pochi casi, comunque, una percentuale va presa come un ordine di grandezza.

`````{tab} Elementare

In una sala operativa, come quella della protezione civile durante
un'alluvione, una lavagna riporta tutto ciò che si sa fino a quel momento,
scritto a mano e cancellabile. Chi entra non chiede a nessuno il permesso di
parlare: guarda la lavagna, valuta se può aggiungere qualcosa, scrive ed esce.
Il meteorologo scrive che il vento sta girando; il tecnico legge quella riga e
corregge una stima che aveva scritto lui stesso mezz'ora prima; nessuno dei due
sa che l'altro esiste.

Il pregio di questa organizzazione è che [si può aggiungere uno specialista
nuovo senza avvisare nessuno]{.pt-matita}: se sa leggere la lavagna e scriverci
sopra, fa già parte del gruppo, e nessuno degli altri deve cambiare qualcosa.
Con il capo cantiere succede il contrario: va informato ogni volta che arriva
un operaio, e ogni operaio in più gli porta via una parte della giornata; la
lavagna, invece, non deve ascoltare nessuno.

I difetti sono due, e li conosce chiunque abbia usato una lavagna vera. Il
primo è la ressa: due persone che scrivono nello stesso punto nello stesso
momento si intralciano, e serve una regola che stabilisca chi scrive prima. La
regola non tiene conto dei gradi: scrive per primo chi in quel momento può
aggiungere l'informazione più utile, e la scelta si ripete riga per riga. Il
secondo difetto è che, guardando la lavagna a fine giornata, non si sa più chi
ha scritto che cosa: c'è un risultato, ma se è sbagliato non si sa da quale
mano sia venuto l'errore.

Non tutto, però, passa dalla lavagna. I conti che ciascuno fa per arrivare alla
propria riga restano sul suo taccuino: trascriverne ogni passaggio intermedio
lo rallenterebbe soltanto, e in certi casi gli impedirebbe di arrivare alla
riga. Se invece il lavoro è sempre lo stesso e l'ordine dei passi è già noto,
radunarsi a ogni giro per decidere chi scrive è tempo sottratto al lavoro: in
quel caso serve una fila, con i compiti già assegnati.

`````

`````{tab} Superiore

L'architettura ha tre componenti. La **blackboard** è una memoria globale
organizzata in *livelli* di astrazione crescente (in Hearsay-II sono sette:
parametro, segmento, sillaba, parola, sequenza di parole, frase e, in cima,
l'interrogazione alla base dati); su di essa risiedono le ipotesi, ciascuna con
il proprio intervallo temporale e un punteggio di credibilità. Le **knowledge
source** sono programmi indipendenti, ciascuno dei quali è una coppia
condizione-azione: la condizione dichiara a quali cambiamenti della lavagna il
modulo reagisce, l'azione specifica che cosa il modulo scrive in risposta. La
terza componente è lo **scheduler**, che a ogni ciclo calcola una priorità per
ogni azione applicabile ed esegue quella di valore atteso più alto; per questo
il controllo è *opportunistico*, anziché prestabilito.

Dal punto di vista topologico la lavagna è una stella il cui centro non è un
agente: nel confronto numerico ha diametro 2 come il supervisore, ma un carico
del 100%, perché ogni interazione fra agenti la attraversa, e un grado massimo
di 15 che non appartiene a nessun agente. La differenza è sostanziale: un
centro che *decide* è limitato dalla propria finestra di contesto e dalla
propria capacità di ragionamento; un centro che *conserva* è limitato dalla
contesa in scrittura e dalla coerenza, cioè da problemi tipici delle basi di
dati (transazioni, versioni, blocchi), che hanno soluzioni note.

Con agenti linguistici, però, la lavagna è testo libero, e manca il controllo di
versione e di conflitto che una base di dati esegue su campi tipizzati: due
scritture incoerenti fra loro si scoprono soltanto facendole leggere a un terzo
agente, oppure imponendo uno schema rigido a ciò che si scrive. In cambio [il
disaccoppiamento è massimo]{.pt-matita}: le knowledge source non si nominano a
vicenda, e aggiungerne una non richiede di modificare le altre.

Gli autori stessi indicano due debolezze, che valgono ancora oggi. La prima
deriva dalla generalità dell'architettura: ogni decisione passa per la
lavagna, una scelta che si è rivelata desiderabile *fra* moduli ma inadatta ai
passaggi intermedi *dentro* un modulo. Per questi passaggi le knowledge source
di Hearsay-II usavano strutture dati private e specializzate: reti sequenziali
per il riconoscitore di parole, una grande matrice di bit delle adiacenze per
quello di sequenze. Costringere queste strutture nello stile della lavagna,
scrivono gli autori, o falliva del tutto o degradava le prestazioni in modo
intollerabile. La seconda debolezza riguarda l'efficienza: decidere a ogni
ciclo quale azione convenga eseguire ha un costo, giustificato soltanto finché
per lo stesso compito non esiste un algoritmo esplicito; appena l'algoritmo è
disponibile, compilarlo ed eseguirlo direttamente rende di più.

A queste due debolezze ne aggiungiamo una terza, che riguarda più da vicino i
sistemi di agenti: la **provenienza**. Con decine di scritture asincrone su una
struttura condivisa, per sapere quale agente abbia prodotto quale contributo
bisogna registrarlo esplicitamente; altrimenti l'informazione va perduta, e con
essa ogni possibilità di attribuzione.

`````

## Il mercato

Le prime quattro topologie presuppongono che si sappia in anticipo chi sa fare
che cosa. Resta da capire come ci si organizza quando non lo si sa: quando gli
agenti disponibili cambiano, quando le loro competenze non sono dichiarate,
quando chi è libero adesso non lo era un minuto prima.

La risposta è antica quanto il commercio: si mette il compito a bando. Chi ha
un lavoro da far svolgere lo annuncia, chi si ritiene capace presenta
un'offerta, e il banditore valuta le offerte e assegna il lavoro. È il
**contract net protocol**, formulato da Reid G. Smith in un articolo del
dicembre 1980 sulle *IEEE Transactions on Computers* {cite}`smith1980contract`.
Nello stesso articolo Smith lo illustra con una rete di sensori distribuiti,
che doveva organizzarsi in autonomia in base ai nodi presenti e alla loro
posizione.

Il mercato permette di assegnare il lavoro durante l'esecuzione, senza che
nessuno tenga l'elenco degli agenti presenti e di ciò che sanno fare. Nessun
agente è designato capo in anticipo: «chi bandisce» e «chi esegue» sono ruoli
che si assumono e si lasciano durante il lavoro, e di solito un agente li
ricopre entrambi nello stesso momento, per contratti diversi. Chi ha vinto un
lavoro può scomporlo e mettere a bando le parti, diventando a sua volta
banditore: una gerarchia esiste, ma è temporanea, e a disegnarla è il lavoro e
non il progettista.

`````{tab} Elementare

Il mercato funziona come un bando di gara, e i messaggi che servono sono
quattro. Con il primo il banditore annuncia: «serve questo lavoro; possono
rispondere solo quelli che hanno il tal requisito; nella risposta scrivetemi
queste cose; c'è tempo fino a giovedì». Con il secondo, chi si sente in grado
risponde con un'offerta. Con il terzo il banditore, dopo aver confrontato le
offerte, assegna il compito a chi gli sembra più adatto. Il quarto messaggio,
spesso dimenticato, è il rapporto finale di chi ha preso il lavoro: senza di
esso il banditore non sa nemmeno se il lavoro è stato svolto.

L'aspetto elegante è che la scelta la fanno in due. Il banditore sceglie fra
chi si è offerto, ma prima ancora ciascuno ha scelto se offrirsi, e per quale
bando: un agente sommerso di lavoro semplicemente non risponde, e il sistema si
riequilibra senza che nessuno tenga l'elenco di chi è libero.

Lo svantaggio si vede altrettanto facilmente: il bando è un lavoro che non
produce niente. Se dieci agenti leggono l'annuncio e cinque preparano
un'offerta, si fanno cinque ragionamenti soltanto per decidere chi dovrà farne
uno. Per i compiti piccoli, quindi, la gara costa più del lavoro che assegna.

C'è poi il problema di chi promette troppo: chi giura di finire in due giorni a
metà prezzo, e poi non mantiene. Nelle gare vere questo caso ha perfino un
nome, l’**offerta anomala**, ed è quella che chi bandisce deve controllare prima
di assegnare il lavoro. Un modello di linguaggio a cui si chiede «sei in grado
di fare questo?» tende a rispondere di sì, e allora [la gara premia chi si
stima meglio, non chi lavora meglio]{.pt-matita}. Il rimedio contro le promesse
è chiedere qualcosa che si possa controllare: un pezzo di lavoro già svolto su
un campione, e il ricordo di come è andata l'ultima volta con quell'agente.

`````

`````{tab} Superiore

Il protocollo prevede quattro messaggi principali. Il primo è l’**annuncio di
compito**, che contiene quattro campi: l’*astrazione del compito* (di che
lavoro si tratta), la *specifica di eleggibilità* (i requisiti minimi per poter
presentare un'offerta, cioè un filtro che serve a ridurre il traffico inutile),
la *specifica dell'offerta* (quali informazioni il banditore chiede) e il
*tempo di scadenza*. Il secondo è l’**offerta**, che descrive il nodo secondo
quanto richiesto dall'annuncio. Il terzo è l’**assegnazione**, che contiene la
*specifica del compito*; il quarto sono i **rapporti**, intermedi e finale.
Smith attribuisce alla negoziazione quattro proprietà: è locale, cioè priva di
controllo centralizzato; lo scambio è bidirezionale; ciascuna parte valuta
secondo il proprio criterio; l'accordo finale avviene per selezione reciproca.

Il costo del protocollo si misura in messaggi. Per collocare un compito fra $N$
candidati servono un annuncio (uno solo se il canale è a diffusione, altrimenti
$N$), fino a $N$ offerte e un'assegnazione:

$$
M(N) \;\le\; N + 2 \quad\text{(in diffusione)},
\qquad
M(N) \;\le\; 2N + 1 \quad\text{(punto a punto)},
$$

dove $M(N)$ è il numero di messaggi necessari per collocare un solo compito.
L'uguaglianza vale quando rispondono tutti i candidati, e la specifica di
eleggibilità serve a ridurre il numero delle offerte.

Con agenti classici i messaggi sono pacchetti di rete, e il loro costo è
trascurabile; con gli LLM, invece, ogni offerta è una chiamata al modello, che
legge l'annuncio e produce una valutazione. Con $N = 10$ candidati e un
annuncio da 2000 token, la gara richiede dell'ordine di
$10 \times 2000 = 20.000$ token in ingresso prima che qualcuno abbia
cominciato a lavorare. Smith esprime lo stesso concetto con una regola
operativa: i compiti messi a contratto devono essere grandi, altrimenti il
lavoro necessario a distribuirli consuma l'accelerazione che la distribuzione
permette di ottenere.

Il secondo costo riguarda la **calibrazione delle offerte**. Il protocollo
assume che un nodo sappia stimare la propria idoneità: l'ipotesi è ragionevole
quando l'offerta è «ho tre sensori acustici a queste coordinate», ma diventa
insostenibile quando a dichiarare di saper svolgere un compito è un modello di
linguaggio. [Il vincitore sistematico diventa l'agente più
ottimista]{.pt-matita}, e l'ottimismo non è correlato con la competenza. È la
*maledizione del vincitore* (*winner's curse*) delle aste: vince chi ha
sovrastimato di più. Se poi l'ottimismo è un tratto stabile di certi agenti, e
non un errore che capita a caso, il fenomeno diventa una selezione avversa
(*adverse selection*): il protocollo seleziona il tipo di partecipante che non
voleva.

Le contromisure sono due, e nessuna delle due fa parte del protocollo. La prima
è rendere l'offerta verificabile: non «so farlo», ma un risultato parziale su
un campione, controllabile dal banditore. La seconda è pesare le offerte con
la storia degli esiti passati. La lezione è la stessa che viene dai fallimenti
reali dei sistemi multi-agente, in cui la verifica inadeguata è una delle tre
famiglie ricorrenti {cite}`cemri2025why`: chi dichiara di saper svolgere un
compito e chi dichiara che il compito è stato svolto bene pongono lo stesso
problema, e il rimedio è lo stesso, cioè qualcosa che il banditore possa
controllare di persona.

`````

## Coordinarsi senza sapere con chi

La lavagna e il mercato hanno una cosa in comune: sono i due modi di
coordinarsi senza un grafo deciso in anticipo, e risolvono lo stesso problema
in modi opposti e simmetrici. Va però evitato un malinteso, cioè che tutti e
due rinuncino ai messaggi diretti: il contract net è fatto *soltanto* di
messaggi diretti, di appena quattro tipi, e la
{numref}`fig-multiagente-topologie` disegna le frecce che vanno dal banditore a
ciascun offerente. Ciò che scompare è il progettista che stabilisce in anticipo
chi scriverà a chi, non il canale di comunicazione.

La lavagna rinuncia al grafo eliminando il destinatario: nessun agente scrive
a un altro, ognuno lascia una traccia in uno spazio comune e reagisce alle
tracce che vi trova. Il coordinamento, dunque, sta nel contenuto dello spazio
comune. Questa idea ha un nome preciso, **stigmergia**, coniato nel 1959 dal
biologo francese Pierre-Paul Grassé per descrivere le termiti, che
ricostruiscono il nido senza progetto e senza capo, reagendo ciascuna a ciò che
le altre hanno già costruito. Sullo stesso meccanismo poggia l'ottimizzazione a
colonia di formiche, descritta nella {doc}`sezione su sciami e simulazioni
<sciami-e-simulazioni>`.

Il mercato vi rinuncia in modo opposto: ogni messaggio ha un destinatario, ma
a sceglierlo non è il progettista, perché lo trova il bando. Gli agenti non si
conoscono, e condividono una grammatica di messaggi (annuncia, offri, assegna)
che permette a due sconosciuti di accordarsi su chi fa che cosa. Nessuno sa chi
risponderà al prossimo annuncio finché qualcuno non risponde, e il grafo di
quella conversazione esiste soltanto dopo che la conversazione è avvenuta. Qui
il coordinamento sta nella forma della conversazione, che è il tema della
sezione su {doc}`protocolli e consenso <protocolli-e-consenso>`: in quella
sezione ogni messaggio porterà scritto in testa che cosa fa, e la decisione
collettiva diventerà una regola di voto.

In altri termini, [quando non si sa in anticipo con chi si parlerà, o si
condivide un posto o si condivide una lingua]{.pt-matita}.

## Scegliere

[La topologia si sceglie in base al compito, mai in base
all'eleganza]{.pt-matita}. Le tre grandezze non dicono quale forma sia
migliore: dicono che cosa si ottiene e che cosa si cede, e il compito stabilisce
quale delle tre cose non si può sacrificare. Resta valida anche l'avvertenza
dell'ipercubo: il compromesso obbligato riguarda chi vuole usare pochi
collegamenti, e non è una legge di natura. Nei sistemi di agenti lo si accetta
perché ogni collegamento in più è altro testo che qualcuno deve leggere, e
perché una maglia senza centro, alla fine, deve mettersi d'accordo.

Un compito formato da parti indipendenti richiede un supervisore, che lo
scompone, distribuisce le parti e ricompone i risultati; il costo del centro è
accettabile, se in cambio c'è un solo posto che fa fede sullo stato del lavoro.
Un compito i cui passi si susseguono uno dopo l'altro, e si possono
verificare uno per uno, richiede una catena, con un controllo dentro ogni
passaggio.

Un compito troppo grande per un solo supervisore richiede una gerarchia, più
larga che alta. Ogni livello in più è un riassunto in più, e le perdite dei
riassunti si moltiplicano fra loro; a parità di agenti, allargare la gerarchia
toglie livelli e accorcia anche le distanze, per cui secondo questi due criteri
una gerarchia più larga è sempre migliore. Il limite viene da un terzo
criterio, la quantità di testo che ciascun capo intermedio riesce a leggere: la
gerarchia si allarga finché quella quantità resta sostenibile, e non oltre,
perché oltre quel punto si è semplicemente ricostruita la stella, con tutti i
suoi difetti.

Un compito in cui contributi di natura diversa devono incontrarsi senza un
ordine stabilito in anticipo richiede una lavagna. Un compito in cui non si sa
chi sa fare che cosa richiede un mercato, purché le parti messe a bando siano
abbastanza grandi da giustificare il costo del bando.

Chi non sa dire in quale di questi casi ricade il proprio compito ottiene
comunque un'informazione utile: non ha ancora capito il compito abbastanza bene
da costruirgli attorno una squadra. Nel frattempo conviene affidarlo a un agente
solo, con un buon foglio di istruzioni e un controllo che sbarra la strada.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un sistema multi-agente è uno schema di chi parla con chi, e si giudica con
  tre domande: quante persone deve attraversare una notizia, quanto lavora chi
  lavora di più, e che cosa resta in funzione se quella persona si ferma.
- Nelle forme in cui fra due partecipanti c'è una strada sola (la fila, il
  capo cantiere, l'organigramma) si ottiene una delle tre cose rinunciando
  alle altre. Non si tratta però di una legge, come mostra l'esempio
  dell'ipercubo: dando a ciascuno qualche collegamento in più, così che fra due
  persone qualsiasi le strade siano parecchie, si possono avere tutte e tre le
  cose insieme. Con gli agenti non lo si fa, perché ogni collegamento in più è,
  a ogni giro, altro testo da leggere e da scrivere (nell'ipercubo più del
  doppio che nell'organigramma), e perché in una maglia nessuno vede
  l'insieme: per arrivare a una risposta, alla fine, bisogna mettersi
  d'accordo.
- Supervisore e lavoratori, cioè il capo cantiere con tanti operai che non si
  parlano fra loro: c'è una persona sola a cui chiedere che cosa sta
  succedendo {cite}`wu2024autogen`. Gli svantaggi sono la sua giornata, che ha
  ventiquattro ore come quella degli altri, e il fatto che, se si ferma lui, si
  ferma tutto. Il rimedio consiste nell'obbligare gli altri a scrivergli meno,
  più che nel dargli più tempo per leggere.
- Catena, cioè la fila (*handoff*): è semplicissima e lascia a tutti la testa
  sgombra, ma non permette di tornare indietro, e chi sta in fondo non ha mai
  visto il foglio di partenza. Se ognuno di sei passaggi riesce novantacinque
  volte su cento, la fila arriva in fondo intatta poco più di settantatré volte
  su cento. Serve quindi un controllo dentro ogni passaggio, non solo alla fine
  {cite}`cemri2025why`.
- Gerarchia, cioè l'organigramma: ha la stessa forma della fila, ma con più
  persone che riferiscono a ciascuno, e per questo la strada si accorcia di
  colpo (con quindici agenti, sei passaggi invece di quattordici). Gli
  svantaggi sono i riassunti, che a ogni livello perdono qualcosa senza dire
  che cosa hanno perso, e la responsabilità che si diluisce. Conviene quindi
  tenerla larga e bassa, ma solo finché ogni capo riesce a leggere ciò che gli
  arriva. Il più carico, inoltre, è un capo intermedio, e non il capo supremo.
- Lavagna condivisa, come quella di una sala operativa: nessuno scrive a
  qualcun altro, tutti scrivono sulla lavagna e reagiscono a ciò che vi
  trovano. È nata con Hearsay-II per capire il parlato, dove suoni, parole,
  grammatica e significato devono contribuire senza un ordine stabilito prima
  {cite}`erman1980hearsay`. Permette di aggiungere uno specialista senza
  avvisare nessuno; gli svantaggi sono la ressa quando si scrive e il fatto che
  a fine giornata non si sa più chi ha scritto che cosa.
- Mercato, cioè il bando di gara (il *contract net* di Smith, 1980
  {cite}`smith1980contract`): chi ha un lavoro lo annuncia, chi si sente in
  grado si offre, il banditore assegna, e chi ha vinto alla fine riferisce.
  Nessuno è capo per decreto, e il sistema si riequilibra da sé, perché chi è
  sommerso di lavoro non risponde. Gli svantaggi sono il bando stesso, che è un
  lavoro che non produce niente, e l’offerta anomala: un modello a cui si
  chiede «sei in grado?» tende a dire di sì, e la gara premia chi si stima
  meglio, non chi lavora meglio.
- Lavagna e mercato sono i due modi di coordinarsi senza sapere in anticipo con
  chi si parlerà: o si condivide un posto (la lavagna, cioè la *stigmergia*,
  che torna con le formiche) o si condivide una lingua (la grammatica del
  bando).
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Un sistema multi-agente è un grafo, in cui i nodi sono gli agenti e gli archi
  i canali, e si progetta su tre grandezze, le stesse delle reti di
  calcolatori: il diametro, il carico sul nodo più sollecitato e ciò che resta
  se quel nodo si ferma. Negli alberi ($|E| = N-1$, $\kappa(G) = 1$) si ottiene
  una delle tre rinunciando alle altre; il vincolo dipende dal numero di archi
  e non dalle tre grandezze, e un grafo simmetrico e ben connesso le ottiene
  tutte insieme (l'ipercubo $Q_4$ ha diametro $4$, carico $21\%$ e connettività
  residua $100\%$, contro $6$, $54\%$ e $37\%$ dell'albero binario, ma con più
  del doppio degli archi). Nei sistemi di agenti non lo si usa, perché il testo
  letto per iterazione va come $2|E|\,\bar{m}$ ($64\bar{m}$ contro i
  $28\bar{m}$ dell'albero: lineare negli archi, non quadratico come nella
  trascrizione condivisa) e perché nessun nodo ha la vista d'insieme:
  l'informazione impiega fino a $\mathrm{diam}(G)$ iterazioni ad attraversare
  la maglia, e una risposta comune richiede un protocollo di consenso. Per gli
  alberi il vincolo si esprime con il limite di Moore, $N \le 1 +
  \Delta\sum_{i=0}^{k-1}(\Delta-1)^i$ con diametro $2k$, e la fragilità
  graduata con la connettività residua $\mathrm{res}(G)$.
- Supervisore e lavoratori (stella): ottimizza il controllo e la
  tracciabilità, perché esiste un solo posto che fa fede sullo stato del
  compito {cite}`wu2024autogen`; gli svantaggi sono il collo di bottiglia e il
  punto singolo di rottura. Il contesto del centro cresce come
  $c_0 + N\bar{m}$, e il rimedio è comprimere i rapporti all'ingresso, non
  allargare la finestra.
- Catena (*handoff*): semplicità massima e contesto pulitissimo, ma nessun arco
  di ritorno, per cui un errore commesso a monte non è più recuperabile a
  valle: con sei passi corretti al 95%, e indipendenti fra loro, la catena
  riesce con probabilità $0{,}95^6 \approx 0{,}74$. Serve un controllo dentro
  ogni anello, non soltanto alla fine {cite}`cemri2025why`.
- Gerarchia: catena e gerarchia sono lo stesso albero con fattore di
  ramificazione diverso, e alzare $b$ porta il diametro da lineare a
  logaritmico ($6$ contro $14$ su quindici agenti). Gli svantaggi sono la
  perdita per riassunto, esponenziale nella profondità, e la responsabilità
  diluita: conviene quindi alzare la ramificazione e ridurre i livelli, ma solo
  finché la finestra $c_0 + b\,\bar{m}$ di ogni supervisore resta gestibile,
  perché, spinta all'estremo, la regola ricostruisce la stella. Il nodo più
  carico è un capo intermedio, non la radice.
- Lavagna condivisa: è nata con Hearsay-II alla Carnegie Mellon per la
  comprensione del parlato, dove acustica, lessico, sintassi e semantica devono
  contribuire senza un ordine prestabilito {cite}`erman1980hearsay`. Ottimizza
  il disaccoppiamento, perché si aggiunge un agente senza toccare gli altri;
  gli svantaggi sono la contesa sulla struttura condivisa e la perdita della
  provenienza. Con agenti linguistici, poi, la lavagna è testo libero,
  senza il controllo dei conflitti che una base di dati esegue su campi
  tipizzati.
- Mercato (il *contract net* di Smith, 1980 {cite}`smith1980contract`):
  annuncio, offerta, assegnazione e rapporto, con ruoli che si assumono e si
  lasciano. Ottimizza l'allocazione senza un pianificatore; gli svantaggi sono
  il costo del bando (fino a $N+2$ messaggi in diffusione e, con gli LLM, fino
  a $N$ inferenze per le sole offerte) e l’offerta anomala, cioè l'agente che
  vince perché si stima meglio, non perché lavora meglio: è la maledizione del
  vincitore, che diventa selezione avversa quando l'ottimismo è un tratto
  stabile.
- Lavagna e mercato sono i due modi di coordinarsi senza un grafo deciso in
  anticipo, ma non senza messaggi: il contract net è fatto solo di messaggi
  diretti. La lavagna rinuncia al destinatario e lascia tracce in un ambiente
  comune (la stigmergia, che torna con le formiche artificiali); il mercato
  rinuncia al grafo fissato, e a trovare il destinatario è il bando. O si
  condivide un posto, o si condivide una lingua.
```

`````

Una topologia stabilisce chi parla con chi, ma non dice ancora che cosa
significhi un messaggio, né come si prenda una decisione quando gli agenti non
sono d'accordo. Sono i due argomenti dei {doc}`protocolli e del consenso
<protocolli-e-consenso>`, e il mercato ne ha già dato un indizio: a due
sconosciuti bastano quattro tipi di messaggio per accordarsi su un lavoro.
